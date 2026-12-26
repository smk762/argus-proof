"""Per-run frame logs, so a ``/run/stream`` run outlives the connection that started it.

A run's worker thread publishes every NDJSON frame into the run's :class:`RunLog`. ``POST /run/stream`` and
``GET /run/{run_id}/stream`` are both *watchers*: each follows the log from its first frame, then live frames until
the run ends. A watcher that disconnects drops its own cursor and nothing else; the run, and every other watcher, go
on. The pattern matches argus-forge's ``server/jobs.py`` (``GET /run/{run_id}/stream`` there replays a training run).

Bounds: a log keeps its first frame (``start``, which carries the run's ``total``) and its last
:data:`MAX_BUFFERED_FRAMES`, so a long speech grid can't grow it without limit. A watcher that falls further behind
than that window resumes at its tail. :class:`RunLogs` drops a finished log :data:`FINISHED_TTL_S` after its run
ended, and keeps at most :data:`MAX_FINISHED_LOGS` finished ones. Logs live in this process only: a restart forgets
them, and the stored report (``GET /report/{run_id}``) is the record after that.

The worker is a plain thread and a watcher is a coroutine on whichever event loop serves its request, so the state is
guarded by a :class:`threading.Lock`, and a publish wakes each watcher on its own loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from itertools import islice

# Frames a run's log keeps besides its first. An image run sends a few per seed (at most 64 seeds), so only a large
# speech grid comes near it.
MAX_BUFFERED_FRAMES = 1000
# How long a finished run's log stays replayable, in seconds.
FINISHED_TTL_S = 15 * 60
# The most finished logs kept at once, however recent.
MAX_FINISHED_LOGS = 64


class _Watcher:
    """One follower's cursor (an absolute frame number) and the event that wakes it, bound to its own loop."""

    __slots__ = ("loop", "pos", "wakeup")

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.wakeup = asyncio.Event()
        self.pos = 0

    def wake(self) -> None:
        # The watcher's loop may be gone (its client left and the server is shutting down): nothing to wake then.
        with contextlib.suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self.wakeup.set)


class RunLog:
    """The frames one run has emitted, readable by any number of watchers."""

    def __init__(self, run_id: str, *, max_frames: int = MAX_BUFFERED_FRAMES, clock: Callable[[], float]) -> None:
        self.run_id = run_id
        self._clock = clock
        self._lock = threading.Lock()
        self._frames: deque[dict] = deque(maxlen=max_frames)
        self._first: dict | None = None
        self._published = 0  # every frame ever published; the window is [_published - len(_frames), _published)
        self._watchers: set[_Watcher] = set()
        self.ended_at: float | None = None

    @property
    def finished(self) -> bool:
        return self.ended_at is not None

    @property
    def last(self) -> dict | None:
        """The newest frame published, or ``None`` before the first."""
        with self._lock:
            return self._frames[-1] if self._frames else None

    def publish(self, frame: dict) -> None:
        """Append *frame* (from any thread) and wake every watcher."""
        with self._lock:
            if self._first is None:
                self._first = frame
            self._frames.append(frame)
            self._published += 1
            watchers = list(self._watchers)
        for watcher in watchers:
            watcher.wake()

    def close(self) -> None:
        """Mark the run ended: every watcher drains what is left and stops. Idempotent."""
        with self._lock:
            if self.ended_at is not None:
                return
            self.ended_at = self._clock()
            watchers = list(self._watchers)
            # A watcher whose reader never resumes would otherwise stay registered for as long as the log is kept.
            self._watchers.clear()
        for watcher in watchers:
            watcher.wake()

    def _take(self, watcher: _Watcher) -> tuple[list[dict], bool]:
        """The frames *watcher* hasn't seen, and whether the run had ended when they were read (so there are no more)."""
        with self._lock:
            done = self.ended_at is not None
            out: list[dict] = []
            if watcher.pos < self._published:
                oldest = self._published - len(self._frames)
                if watcher.pos == 0 and self._first is not None:
                    out.append(self._first)  # the first frame always leads, even once it has left the window
                    watcher.pos = 1
                start = max(watcher.pos, oldest)
                out.extend(islice(self._frames, start - oldest, None))
                watcher.pos = self._published
            return out, done

    async def follow(self) -> AsyncIterator[dict]:
        """Yield every retained frame from the first, then live ones until the run ends."""
        watcher = _Watcher()
        with self._lock:
            if self.ended_at is None:  # nothing publishes after close, so a finished run needs no wakeups
                self._watchers.add(watcher)
        try:
            while True:
                # Clear before reading: a publish after this point sets it again, so the wait below can't sleep
                # through a frame this pass didn't see.
                watcher.wakeup.clear()
                frames, done = self._take(watcher)
                for frame in frames:
                    yield frame
                if done:
                    return
                await watcher.wakeup.wait()
        finally:
            with self._lock:
                self._watchers.discard(watcher)

    def n_watchers(self) -> int:
        with self._lock:
            return len(self._watchers)


class RunLogs:
    """The logs of the runs this process is running or ran recently, by run id."""

    def __init__(
        self,
        *,
        max_frames: int = MAX_BUFFERED_FRAMES,
        ttl_s: float = FINISHED_TTL_S,
        max_finished: int = MAX_FINISHED_LOGS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_frames = max_frames
        self._ttl_s = ttl_s
        self._max_finished = max_finished
        self._clock = clock
        self._lock = threading.Lock()
        self._logs: dict[str, RunLog] = {}

    def open(self, run_id: str) -> RunLog:
        """A new, empty log for *run_id*, replacing a finished (or error-terminated) run's log of the same id.

        Raises :class:`RuntimeError` if *run_id* already has an active log.
        """
        log = RunLog(run_id, max_frames=self._max_frames, clock=self._clock)
        with self._lock:
            self._prune()
            existing = self._logs.get(run_id)
            if existing is not None and not existing.finished and (existing.last or {}).get("type") != "error":
                raise RuntimeError(f"run {run_id!r} already has an open log")
            self._logs[run_id] = log
        return log

    def get(self, run_id: str) -> RunLog | None:
        with self._lock:
            self._prune()
            return self._logs.get(run_id)

    def forget(self, run_id: str | None = None) -> None:
        """Drop *run_id*'s log, or every log when it is ``None`` (a purge).

        The caller holds the claim on what it forgets, so no run is writing to it. The log may still be open: a
        worker releases its claim just before it closes the log, and keeping that log would refuse the purged id
        until it expires. Its watchers hold the log itself, so they still see it close.
        """
        with self._lock:
            if run_id is None:
                self._logs.clear()
            else:
                self._logs.pop(run_id, None)

    def _prune(self) -> None:
        now = self._clock()
        finished = sorted(
            (log for log in self._logs.values() if log.ended_at is not None), key=lambda log: log.ended_at or 0.0
        )
        expired = [log for log in finished if now - (log.ended_at or 0.0) >= self._ttl_s]
        overflow = finished[len(expired) :][: max(0, len(finished) - len(expired) - self._max_finished)]
        for log in [*expired, *overflow]:
            self._logs.pop(log.run_id, None)
