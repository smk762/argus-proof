"""Re-attaching to a /run/stream run: GET /run/{run_id}/stream, and the run outliving its client.

The HTTP tests drive the ASGI app directly rather than through TestClient, which buffers a whole response: here a
client can read part of a stream and then disconnect, the way a browser tab closing does.
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest
from fakebackend import FakeBackend
from fastapi.testclient import TestClient

from argus_proof.server import create_app
from argus_proof.server.runlog import RunLog, RunLogs

PAYLOAD = {"lora": "subject.safetensors", "base_checkpoint": "sdxl.safetensors", "prompt": "x", "seeds": [1, 2]}
# What a two-seed fake run streams, in order.
FRAME_TYPES = ["start", "image", "progress", "image", "progress", "done", "scoring", "complete"]


class PausingBackend(FakeBackend):
    """A fake backend that stops after its first image until the test lets it go on."""

    def __init__(self) -> None:
        super().__init__()
        self.paused = threading.Event()
        self.resume = threading.Event()

    def generate(self, spec, out_dir, progress=None):  # noqa: ANN001, ANN201
        def gated(event) -> None:  # noqa: ANN001
            progress(event)
            if event.type == "image" and event.seed == spec.seeds[0]:
                self.paused.set()
                assert self.resume.wait(10), "the test never resumed the run"

        return super().generate(spec, out_dir, progress=gated)


@pytest.fixture
def backend(monkeypatch) -> PausingBackend:  # noqa: ANN001
    import argus_proof.evaluate as evaluate

    fake = PausingBackend()
    monkeypatch.setattr(evaluate, "backend_from_env", lambda *a, **k: fake)
    return fake


@pytest.fixture
def app(tmp_path: Path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.delenv("ARGUS_PROOF_READ_ONLY", raising=False)
    return create_app(open_without_token=True, reports_dir=str(tmp_path / "reports"), runs_dir=str(tmp_path / "runs"))


async def _request(app, method: str, path: str, body: dict | None = None, *, leave_after: int | None = None):  # noqa: ANN001, ANN202
    """One request through the ASGI app: ``(status, headers, frames)``. With *leave_after*, the client disconnects
    once it has read that many frames."""
    data = json.dumps(body).encode() if body is not None else b""
    gone = asyncio.Event()
    sent_body = False
    status: list[int] = []
    headers: dict[str, str] = {}
    buf = bytearray()

    async def receive() -> dict:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": data, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        if message["type"] == "http.response.start":
            status.append(message["status"])
            headers.update({k.decode().lower(): v.decode() for k, v in message.get("headers", [])})
        elif message["type"] == "http.response.body":
            buf.extend(message.get("body", b""))
            if leave_after is not None and buf.count(b"\n") >= leave_after:
                gone.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    await app(scope, receive, send)
    frames = [json.loads(line) for line in bytes(buf).splitlines() if line.strip()]
    return status[0], headers, frames


async def _until(predicate, timeout: float = 5.0) -> None:  # noqa: ANN001
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_a_client_that_leaves_mid_run_reattaches_and_sees_earlier_and_later_frames(app, backend) -> None:  # noqa: ANN001
    status, headers, first = await _request(app, "POST", "/run/stream", {**PAYLOAD, "run_id": "r1"}, leave_after=2)
    assert status == 200 and headers["x-run-id"] == "r1"
    assert [f["type"] for f in first] == ["start", "image"]
    assert await asyncio.to_thread(backend.paused.wait, 5)

    log = app.state.run_logs.get("r1")
    assert log is not None and not log.finished  # the client left; the run did not stop
    watch = asyncio.create_task(_request(app, "GET", "/run/r1/stream"))
    await _until(lambda: log.n_watchers() == 1)  # attached while the run is paused mid-way
    backend.resume.set()
    status, headers, frames = await watch

    assert status == 200 and headers["x-run-id"] == "r1"
    assert headers["content-type"].startswith("application/x-ndjson")
    assert [f["type"] for f in frames] == FRAME_TYPES  # the frames before it attached, then the live ones
    assert frames[:2] == first
    assert frames[-1]["report"]["n_images"] == 2
    # and the run it watched stored its report
    assert TestClient(app).get("/report/r1").status_code == 200


async def test_two_watchers_follow_one_run_and_one_leaving_affects_neither_the_run_nor_the_other(
    app,  # noqa: ANN001
    backend,  # noqa: ANN001
) -> None:
    run = asyncio.create_task(_request(app, "POST", "/run/stream", {**PAYLOAD, "run_id": "r2"}))
    assert await asyncio.to_thread(backend.paused.wait, 5)
    log = app.state.run_logs.get("r2")
    stays = asyncio.create_task(_request(app, "GET", "/run/r2/stream"))
    leaves = asyncio.create_task(_request(app, "GET", "/run/r2/stream", leave_after=1))
    _, _, left_with = await leaves  # it left mid-run, with the frames the run had sent so far
    assert 1 <= len(left_with) <= 2 and [f["type"] for f in left_with] == FRAME_TYPES[: len(left_with)]
    await _until(lambda: log.n_watchers() == 2)  # the POST client and the one that stayed
    backend.resume.set()

    (_, _, started_it), (_, _, stayed) = await asyncio.gather(run, stays)
    assert [f["type"] for f in started_it] == FRAME_TYPES
    assert stayed == started_it
    assert log.finished and log.n_watchers() == 0


async def test_a_finished_run_is_replayed_and_the_stream_closes(app, backend) -> None:  # noqa: ANN001
    backend.resume.set()
    _, _, original = await _request(app, "POST", "/run/stream", {**PAYLOAD, "run_id": "r3"})
    status, _, replay = await _request(app, "GET", "/run/r3/stream")
    assert status == 200
    assert replay == original and replay[-1]["type"] == "complete"


def test_shutdown_waits_for_a_run_whose_client_left(app, backend) -> None:  # noqa: ANN001
    # The client's leaving holds no request open, so only the lifespan's drain keeps the server up for the run.
    client = TestClient(app)
    client.__enter__()
    status, _, first = asyncio.run(_request(app, "POST", "/run/stream", {**PAYLOAD, "run_id": "r1"}, leave_after=2))
    assert status == 200 and [f["type"] for f in first] == ["start", "image"]
    assert backend.paused.wait(5)
    threading.Timer(0.2, backend.resume.set).start()
    client.__exit__(None, None, None)  # shutdown: returns only once the run has ended

    log = app.state.run_logs.get("r1")
    assert log is not None and log.finished
    assert TestClient(app).get("/report/r1").status_code == 200


def test_an_unknown_run_is_404_pointing_at_its_report(app) -> None:  # noqa: ANN001
    resp = TestClient(app).get("/run/nope/stream")
    assert resp.status_code == 404
    assert "/report/nope" in resp.json()["detail"]


def test_reattach_is_a_read_and_stays_open_in_read_only_mode(tmp_path: Path) -> None:
    client = TestClient(create_app(reports_dir=str(tmp_path), read_only=True))
    assert client.post("/run/stream", json=PAYLOAD).status_code == 403
    assert client.get("/run/r/stream").status_code == 404  # not refused: there is just no such run


def test_reattach_needs_no_token_when_writes_do(tmp_path: Path, backend, monkeypatch) -> None:  # noqa: ANN001
    """GET /run/{run_id}/stream is a read: a watcher without the service token re-attaches, and X-Run-Id still names
    the run for the authorised client that started it (docs/adr/0019)."""
    backend.resume.set()
    monkeypatch.setenv("ARGUS_PROOF_API_TOKEN", "s3cret-token")
    client = TestClient(create_app(reports_dir=str(tmp_path / "rep"), runs_dir=str(tmp_path / "runs")))
    run = {**PAYLOAD, "run_id": "tok"}
    assert client.post("/run/stream", json=run).status_code == 401
    started = client.post("/run/stream", json=run, headers={"Authorization": "Bearer s3cret-token"})
    assert started.status_code == 200 and started.headers["x-run-id"] == "tok"
    watched = client.get("/run/tok/stream")
    assert watched.status_code == 200 and watched.headers["x-run-id"] == "tok"


def test_a_purge_forgets_the_run_log(tmp_path: Path, backend) -> None:  # noqa: ANN001
    backend.resume.set()
    client = TestClient(
        create_app(
            open_without_token=True, reports_dir=str(tmp_path / "rep"), runs_dir=str(tmp_path / "runs"), devmode=True
        )
    )
    assert client.post("/run/stream", json={**PAYLOAD, "run_id": "gone"}).status_code == 200
    assert client.get("/run/gone/stream").status_code == 200
    assert client.post("/purge/gone", json={"confirm": "purge"}).status_code == 200
    assert client.get("/run/gone/stream").status_code == 404


@pytest.mark.parametrize("purge", ["/purge/gone", "/purge"])
def test_a_purge_before_the_worker_closes_its_log_frees_the_run_id(tmp_path: Path, backend, monkeypatch, purge) -> None:  # noqa: ANN001
    # The worker releases its claim just before it closes the log. A purge in between left the 'complete' log behind,
    # so the purged id was refused until the log expired (audit pack-argus-proof-c9f7ccf016).
    backend.resume.set()
    app = create_app(
        open_without_token=True, reports_dir=str(tmp_path / "rep"), runs_dir=str(tmp_path / "runs"), devmode=True
    )
    close = RunLog.close
    purged: list[int] = []

    def purge_then_close(log: RunLog) -> None:
        if not purged:
            purged.append(asyncio.run(_request(app, "POST", purge, {"confirm": "purge"}))[0])
        close(log)

    monkeypatch.setattr(RunLog, "close", purge_then_close)
    client = TestClient(app)
    run = {**PAYLOAD, "run_id": "gone"}
    assert client.post("/run/stream", json=run).status_code == 200
    assert purged == [200]
    assert client.get("/run/gone/stream").status_code == 404
    assert client.post("/run/stream", json=run).status_code == 200  # the id is free again


# ---------------------------------------------------------------------------
# the log itself: bounds and retention
# ---------------------------------------------------------------------------


async def _read(log: RunLog) -> list[dict]:
    return [frame async for frame in log.follow()]


async def test_the_log_keeps_its_first_frame_and_its_last_frames() -> None:
    log = RunLog("r", max_frames=3, clock=lambda: 0.0)
    for i in range(10):
        log.publish({"n": i})
    log.close()
    assert [f["n"] for f in await _read(log)] == [0, 7, 8, 9]


async def test_a_watcher_that_falls_behind_the_window_resumes_at_its_tail() -> None:
    log = RunLog("r", max_frames=3, clock=lambda: 0.0)
    log.publish({"n": 0})
    log.publish({"n": 1})
    follower = log.follow()
    assert [await anext(follower), await anext(follower)] == [{"n": 0}, {"n": 1}]
    for i in range(2, 10):
        log.publish({"n": i})
    log.close()
    assert [f["n"] async for f in follower] == [7, 8, 9]


async def test_a_watcher_that_leaves_unregisters_and_the_log_goes_on() -> None:
    log = RunLog("r", clock=lambda: 0.0)
    log.publish({"n": 0})
    leaving, staying = log.follow(), log.follow()
    assert await anext(leaving) == {"n": 0}
    assert await anext(staying) == {"n": 0}
    pending = asyncio.ensure_future(anext(staying))
    await _until(lambda: log.n_watchers() == 2)
    await leaving.aclose()
    assert log.n_watchers() == 1
    log.publish({"n": 1})
    assert await pending == {"n": 1}
    log.close()
    assert [f async for f in staying] == []


def test_finished_logs_are_dropped_after_the_ttl_and_running_ones_never() -> None:
    now = [0.0]
    logs = RunLogs(ttl_s=10, clock=lambda: now[0])
    done, running = logs.open("done"), logs.open("running")
    done.close()
    now[0] = 9.9
    assert logs.get("done") is done
    now[0] = 10.0
    assert logs.get("done") is None
    now[0] = 1e9
    assert logs.get("running") is running


def test_only_the_most_recent_finished_logs_are_kept() -> None:
    now = [0.0]
    logs = RunLogs(max_finished=2, clock=lambda: now[0])
    for i, run_id in enumerate(["a", "b", "c"]):
        now[0] = float(i)
        logs.open(run_id).close()
    assert logs.get("a") is None
    assert logs.get("b") is not None and logs.get("c") is not None


def test_a_new_run_replaces_a_finished_log_of_the_same_id() -> None:
    logs = RunLogs(clock=lambda: 0.0)
    old = logs.open("r")
    old.publish({"n": 0})
    old.close()
    new = logs.open("r")
    assert new is not old and logs.get("r") is new


def test_a_refused_log_open_releases_the_run_claim(app, backend) -> None:  # noqa: ANN001
    """An unfinished empty log is not reattachable, so a new run can claim the id; open() then refuses.
    That refusal must not leave the id in active_runs."""
    app.state.run_logs.open("held")
    client = TestClient(app, raise_server_exceptions=False)
    payload = {**PAYLOAD, "run_id": "held"}
    first = client.post("/run/stream", json=payload)
    assert first.status_code == 500
    second = client.post("/run/stream", json=payload)
    assert second.status_code != 409


def test_cancel_after_input_reads_does_not_leak_the_run_claim(app, backend, monkeypatch) -> None:  # noqa: ANN001
    """If the request is cancelled after the export reads return, the id must not stay claimed."""
    from fastapi.concurrency import run_in_threadpool as real_pool

    calls = {"n": 0}

    async def cancel_after_first(fn, *args, **kwargs):  # noqa: ANN001, ANN202
        result = await real_pool(fn, *args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            raise asyncio.CancelledError
        return result

    monkeypatch.setattr("argus_proof.server.app.run_in_threadpool", cancel_after_first)
    client = TestClient(app, raise_server_exceptions=False)
    payload = {**PAYLOAD, "run_id": "cancel-me"}
    first = client.post("/run/stream", json=payload)
    assert first.status_code != 200
    monkeypatch.setattr("argus_proof.server.app.run_in_threadpool", real_pool)
    again = client.post("/run/stream", json=payload)
    assert again.status_code == 200


def test_open_refuses_to_replace_a_running_log() -> None:
    logs = RunLogs(clock=lambda: 0.0)
    empty = logs.open("empty")
    with pytest.raises(RuntimeError, match="already has an open log"):
        logs.open("empty")
    assert logs.get("empty") is empty

    live = logs.open("r")
    live.publish({"type": "start", "n": 0})
    with pytest.raises(RuntimeError, match="already has an open log"):
        logs.open("r")
    assert logs.get("r") is live
