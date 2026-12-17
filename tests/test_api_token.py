"""The service token on write routes (argus-cortex ADR-0012, docs/adr/0019).

Every route that isn't a read needs ``ARGUS_PROOF_API_TOKEN`` as a bearer token. Unset, a loopback-bound ``serve``
stays open and anything else is a 503; set, it is required on loopback too. The read-only and cross-site guards
answer first.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from argus_proof.cli import app as cli
from argus_proof.server import create_app

API_TOKEN_ENV = "ARGUS_PROOF_API_TOKEN"  # peers.peer_token_env("proof"); a literal, so this file runs on any tree

TOKEN = "s3cret-token"
DOCKERFILE = Path(__file__).resolve().parents[1] / "Dockerfile"

# Every route that isn't a read, with the devmode purge routes registered.
WRITES = [
    ("POST", "/run/stream"),
    ("POST", "/score"),
    ("PUT", "/report/r1"),
    ("POST", "/report/r1/hitl"),
    ("POST", "/report/r1/refine"),
    ("POST", "/purge/r1"),
    ("POST", "/purge"),
]


def _app(tmp_path: Path, **kwargs) -> TestClient:  # noqa: ANN003
    return TestClient(create_app(reports_dir=str(tmp_path / "reports"), runs_dir=str(tmp_path / "runs"), **kwargs))


def test_the_token_is_the_suite_wide_name() -> None:
    """One suite-file line reaches proof and its callers, which read ``peers.peer_token_env("proof")``."""
    from argus_cortex.peers import peer_token_env

    from argus_proof.server import app as server

    assert server.API_TOKEN_ENV == peer_token_env("proof") == API_TOKEN_ENV


@pytest.mark.parametrize(("method", "path"), WRITES)
def test_without_a_token_every_write_is_closed_by_default(tmp_path: Path, method: str, path: str) -> None:
    """An app nobody said is loopback-only is closed: 503 naming the variable, before the route runs."""
    resp = _app(tmp_path, devmode=True).request(method, path, json={})
    assert resp.status_code == 503
    assert API_TOKEN_ENV in resp.json()["detail"]


def test_reads_need_no_token(tmp_path: Path) -> None:
    client = _app(tmp_path)
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["api_token_required"] is True
    assert client.get("/reports").status_code == 200
    assert client.options("/run/stream").status_code != 503


def test_a_loopback_server_runs_open_without_a_token(tmp_path: Path) -> None:
    client = _app(tmp_path, open_without_token=True)
    assert client.post("/run/stream", json={}).status_code == 422  # the empty body, past the token check
    assert client.get("/health").json()["api_token_required"] is False


def test_a_set_token_is_required_on_loopback_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once set, the token closes a loopback serve too: that is how a proof behind a same-host proxy closes."""
    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    monkeypatch.setenv("ARGUS_PROOF_REPORTS_DIR", str(tmp_path / "reports"))
    client, _ = _serve(monkeypatch, ["serve", "--port", "9"])  # the loopback default
    missing = client.post("/run/stream", json={})
    assert missing.status_code == 401 and missing.headers["www-authenticate"] == "Bearer"
    assert client.post("/run/stream", json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/run/stream", json={}, headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 422
    assert client.get("/health").json()["api_token_required"] is True


def test_read_only_and_cross_site_refusals_answer_before_the_token(tmp_path: Path) -> None:
    """The public demo host sets no token: its writes stay a 403 (read-only), never a 503 a client can't explain."""
    read_only = _app(tmp_path, read_only=True).post("/run/stream", json={})
    assert read_only.status_code == 403 and "read-only" in read_only.json()["detail"]
    cross = _app(tmp_path).post("/run/stream", json={}, headers={"Origin": "https://evil.example"})
    assert cross.status_code == 403 and "cross-site" in cross.json()["detail"]


def _serve(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> tuple[TestClient, str]:
    """Run ``argus-proof serve`` with *args*, capturing the app it would hand uvicorn."""
    import uvicorn

    served: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: served.update(app=application, **kw))
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    return TestClient(served["app"]), result.output


def test_serve_opens_writes_only_on_a_loopback_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # audit pack-argus-proof-2619ffa1d6
    monkeypatch.setenv("ARGUS_PROOF_REPORTS_DIR", str(tmp_path / "reports"))
    local, said = _serve(monkeypatch, ["serve", "--port", "9"])
    assert local.post("/run/stream", json={}).status_code == 422
    assert "Warning" not in said

    wide, said = _serve(monkeypatch, ["serve", "--port", "9", "--host", "0.0.0.0"])
    resp = wide.post("/run/stream", json={})
    assert resp.status_code == 503 and API_TOKEN_ENV in resp.json()["detail"]
    assert f"Warning: binding 0.0.0.0 with {API_TOKEN_ENV} unset" in said


def test_the_image_command_closes_writes_until_the_token_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # audit pack-argus-proof-e47ff82ceb
    """The Dockerfile's CMD binds every interface with --cors: no write may run there without the token, and --cors
    stays the localhost studio origin, never a wildcard."""
    cmd = next(line for line in DOCKERFILE.read_text().splitlines() if line.startswith("CMD "))
    argv = json.loads(cmd.removeprefix("CMD "))
    assert argv[:2] == ["argus-proof", "serve"] and "--cors-any" not in argv
    monkeypatch.setenv("ARGUS_PROOF_REPORTS_DIR", str(tmp_path / "reports"))

    client, _ = _serve(monkeypatch, argv[1:])
    assert client.post("/run/stream", json={}).status_code == 503
    assert "access-control-allow-origin" not in client.get("/health", headers={"Origin": "https://x.example"}).headers

    monkeypatch.setenv(API_TOKEN_ENV, TOKEN)
    assert client.post("/run/stream", json={}, headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 422
