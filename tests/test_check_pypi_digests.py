"""scripts/check_pypi_digests.py: the release refuses to skip a PyPI file whose bytes differ from the one it built
(audit pack-argus-proof-b3db933304)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_pypi_digests.py"


@pytest.fixture
def check_pypi_digests() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_pypi_digests", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dist(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    dist = tmp_path / "dist"
    dist.mkdir()
    files = {"argus_proof-1.2.3-py3-none-any.whl": b"wheel", "argus_proof-1.2.3.tar.gz": b"sdist"}
    for name, data in files.items():
        (dist / name).write_bytes(data)
    return dist, {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def test_the_digest_check_refuses_only_a_same_named_file_with_other_bytes(
    tmp_path: Path, check_pypi_digests: ModuleType
) -> None:
    dist, digests = _dist(tmp_path)
    assert check_pypi_digests.mismatches(dist, {}) == []
    assert check_pypi_digests.mismatches(dist, digests) == []
    assert check_pypi_digests.mismatches(dist, {"argus_proof-1.2.3.tar.gz": digests["argus_proof-1.2.3.tar.gz"]}) == []
    tampered = {**digests, "argus_proof-1.2.3-py3-none-any.whl": "0" * 64}
    assert check_pypi_digests.mismatches(dist, tampered) == ["argus_proof-1.2.3-py3-none-any.whl"]


def test_the_digest_check_asks_pypi_for_the_wheels_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_pypi_digests: ModuleType
) -> None:
    dist, digests = _dist(tmp_path)
    asked: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        asked.append(url)
        if url.endswith("/9.9.9/json"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        urls = [{"filename": n, "digests": {"sha256": "0" * 64}} for n in digests]
        return io.BytesIO(json.dumps({"urls": urls}).encode())

    class Opener:
        open = staticmethod(urlopen)

    monkeypatch.setattr(check_pypi_digests, "_opener", Opener)
    assert check_pypi_digests.release_files("argus_proof", "9.9.9") == {}
    assert check_pypi_digests.main(["check", str(dist)]) == 1
    assert asked[-1] == "https://pypi.org/pypi/argus_proof/1.2.3/json"


def test_the_digest_check_opens_only_https(check_pypi_digests: ModuleType) -> None:
    with pytest.raises(ValueError, match="non-https"):
        check_pypi_digests.release_files("argus_proof", "1.2.3", index="file:///etc")
    opener = check_pypi_digests._opener()
    assert {type(h) for h in opener.handlers}.isdisjoint(
        {check_pypi_digests.urllib.request.FileHandler, check_pypi_digests.urllib.request.FTPHandler}
    )
    assert any(isinstance(h, check_pypi_digests.urllib.request.HTTPSHandler) for h in opener.handlers)


def test_the_digest_check_quotes_name_and_version_into_the_url(
    monkeypatch: pytest.MonkeyPatch, check_pypi_digests: ModuleType
) -> None:
    asked: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        asked.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    class Opener:
        open = staticmethod(urlopen)

    monkeypatch.setattr(check_pypi_digests, "_opener", Opener)
    assert check_pypi_digests.release_files("argus_proof/../other", "1.2.3?x#y") == {}
    assert asked == ["https://pypi.org/pypi/argus_proof%2F..%2Fother/1.2.3%3Fx%23y/json"]


def test_a_redirect_off_https_is_refused(check_pypi_digests: ModuleType) -> None:
    handler = check_pypi_digests._HTTPSOnlyRedirect()
    request = urllib.request.Request("https://pypi.org/pypi/argus-proof/1.2.3/json")
    with pytest.raises(urllib.error.HTTPError, match="non-https"):
        handler.redirect_request(request, None, 302, "Found", {}, "http://evil.example/json")


def test_the_final_url_has_to_stay_https(monkeypatch: pytest.MonkeyPatch, check_pypi_digests: ModuleType) -> None:
    class Response(io.BytesIO):
        def geturl(self) -> str:
            return "http://evil.example/json"

    class Opener:
        @staticmethod
        def open(url: str, timeout: float) -> Response:
            return Response(b'{"urls": []}')

    monkeypatch.setattr(check_pypi_digests, "_opener", Opener)
    with pytest.raises(ValueError, match="non-https"):
        check_pypi_digests.release_files("argus_proof", "1.2.3")


def test_wheels_from_two_releases_are_refused_before_any_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_pypi_digests: ModuleType
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "argus_proof-1.2.3-py3-none-any.whl").write_bytes(b"a")
    (dist / "argus_proof-9.9.9-py3-none-any.whl").write_bytes(b"b")
    asked: list[tuple[str, str]] = []
    monkeypatch.setattr(check_pypi_digests, "release_files", lambda name, version: asked.append((name, version)) or {})
    assert check_pypi_digests.main(["check", str(dist)]) == 1
    assert asked == []
