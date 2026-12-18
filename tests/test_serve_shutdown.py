"""What a SIGTERM does to ``argus-proof serve`` while a ``/run/stream`` run is going.

uvicorn waits for open responses before it runs the app's lifespan shutdown, and a ``/run/stream`` response stays
open for the whole run, so with no ``timeout_graceful_shutdown`` a stop waited as long as the run did and a container's
stop grace killed the process first. Once uvicorn's shutdown returns it re-raises the SIGTERM, which ends the process
there and then (as PID 1 the re-raise is ignored, but the run threads are daemons, so the process still exits), so
whatever the lifespan shutdown doesn't wait for is cut off.

These start the server in a subprocess (no GPU: the shared fake backend, held mid-run until the test lets it go),
send it a real SIGTERM, and check the order: the stream is closed after the graceful timeout, the run goes on and
stores its report, and only then does the process exit.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="sends SIGTERM")

GRACE_S = 1
TESTS = Path(__file__).parent

_SERVER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path

    sys.path.insert(0, sys.argv[1])
    from fakebackend import FakeBackend

    import argus_proof.evaluate as evaluate
    import argus_proof.server.app as server_app
    from argus_proof.cli import app

    root = Path(sys.argv[2])
    server_app.RUN_DRAIN_TIMEOUT_S = float(sys.argv[3])

    class HeldBackend(FakeBackend):
        def generate(self, spec, out_dir, progress=None):
            (root / "started").touch()
            while not (root / "release").exists():
                time.sleep(0.05)
            return super().generate(spec, out_dir, progress=progress)

    evaluate.backend_from_env = lambda *a, **k: HeldBackend()
    app(["serve", "--port", sys.argv[4], "--graceful-timeout", sys.argv[5]])
    """
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for(check, what: str, timeout: float = 20) -> None:  # noqa: ANN001
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def _start(tmp_path: Path, drain_s: float) -> tuple[subprocess.Popen, str]:
    script = tmp_path / "serve.py"
    script.write_text(_SERVER, encoding="utf-8")
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if k not in ("ARGUS_PROOF_READ_ONLY", "ARGUS_GPU_BROKER_URL")}
    env |= {"ARGUS_PROOF_REPORTS_DIR": str(tmp_path / "reports"), "ARGUS_PROOF_RUNS_DIR": str(tmp_path / "runs")}
    # A pipe fills and then blocks the server on write. A file does not, so the drain timing stays the server's.
    log_path = tmp_path / "server.log"
    log_file = log_path.open("w", buffering=1, encoding="utf-8")
    try:
        proc = subprocess.Popen(  # noqa: S603 - our own interpreter on our own script
            [sys.executable, str(script), str(TESTS), str(tmp_path), str(drain_s), str(port), str(GRACE_S)],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    finally:
        log_file.close()
    base = f"http://127.0.0.1:{port}"

    def up() -> bool:
        assert proc.poll() is None, log_path.read_text(encoding="utf-8") or "server exited"
        try:
            return httpx.get(f"{base}/health?checks=0", timeout=1).status_code == 200
        except httpx.HTTPError:
            return False

    _wait_for(up, "the server to start")
    return proc, base


def _stop_mid_run(proc: subprocess.Popen, base: str, tmp_path: Path) -> tuple[list[dict], float]:
    """Open a run, SIGTERM the server once it is going, and read the stream to its end."""
    payload = {"lora": "l", "base_checkpoint": "c", "prompt": "p", "seeds": [1], "run_id": "in-flight"}
    frames: list[dict] = []
    with (
        httpx.Client(base_url=base, timeout=30) as client,
        client.stream("POST", "/run/stream", json=payload) as resp,
    ):
        assert resp.status_code == 200
        _wait_for((tmp_path / "started").exists, "the run to start")
        stopping = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        try:
            for line in resp.iter_lines():
                if line.strip():
                    frames.append(json.loads(line))
        except httpx.HTTPError:
            pass  # cut mid-body
        return frames, time.monotonic() - stopping


def test_a_sigterm_closes_the_run_stream_after_the_graceful_timeout_then_waits_for_the_run(tmp_path: Path) -> None:
    proc, base = _start(tmp_path, drain_s=60)
    try:
        frames, cut_after = _stop_mid_run(proc, base, tmp_path)
        # The open stream no longer holds the stop open for the whole run: it is closed at the graceful timeout.
        assert cut_after < GRACE_S + 5, f"the open stream held the stop for {cut_after:.1f}s"
        assert not any(f["type"] in ("complete", "generated", "error") for f in frames)
        # ... and the shutdown then waits for the run rather than exiting under it.
        time.sleep(0.5)
        assert proc.poll() is None, "the process exited with a run still going"
        assert not (tmp_path / "reports" / "in-flight.json").exists()
        (tmp_path / "release").touch()
        proc.wait(30)
    finally:
        (tmp_path / "release").touch()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == -signal.SIGTERM  # uvicorn re-raises the signal once its shutdown is done
    report = json.loads((tmp_path / "reports" / "in-flight.json").read_text(encoding="utf-8"))
    assert report["run_id"] == "in-flight"


def test_a_run_past_the_drain_timeout_is_cut_off(tmp_path: Path) -> None:
    """A hung engine can't hold the process open: past the drain the process exits and the run stores nothing."""
    proc, base = _start(tmp_path, drain_s=1)
    try:
        _stop_mid_run(proc, base, tmp_path)
        proc.wait(30)
    finally:
        (tmp_path / "release").touch()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == -signal.SIGTERM
    assert not (tmp_path / "reports" / "in-flight.json").exists()
