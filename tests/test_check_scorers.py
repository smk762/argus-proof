"""scripts/check_scorers.py: a hung ``ldd`` cannot hold the CUDA-library check forever
(audit pack-argus-proof-ae565b5d81)."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shlex
import signal
import sys
import threading
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_scorers.py"
# Longer than both patched waits, shorter than the hung child's sleep, so a missing timeout fails here.
BOUND_S = 3.0


@pytest.fixture
def check_scorers() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_scorers", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: ModuleType, body: str) -> Path:
    """Make ``missing_cuda_libs`` reach ``body`` as ``ldd``, and shorten the timeout when the fix defines one."""
    pidfile = tmp_path / "ldd.pid"
    ldd = tmp_path / "ldd"
    ldd.write_text(body, encoding="utf-8")
    ldd.chmod(0o755)
    ort = tmp_path / "onnxruntime"
    capi = ort / "capi"
    capi.mkdir(parents=True)
    (capi / "libonnxruntime_providers_cuda.so").write_bytes(b"")
    fake = ModuleType("onnxruntime")
    fake.__file__ = str(ort / "__init__.py")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setattr(module.importlib.metadata, "distribution", lambda _name: object())
    monkeypatch.setattr(module.shutil, "which", lambda name: str(ldd) if name == "ldd" else None)
    if hasattr(module, "LDD_TIMEOUT_S"):
        monkeypatch.setattr(module, "LDD_TIMEOUT_S", 0.2)
    return pidfile


def _hung_ldd(pidfile: Path) -> str:
    # Ignores SIGTERM, as a stuck child can. Only SIGKILL, or giving up on the wait, ends it.
    return f"#!/bin/sh\necho $$ > {shlex.quote(str(pidfile))}\ntrap '' TERM\nexec sleep 60\n"


def _within(module: ModuleType, seconds: float) -> list[str]:
    holder: dict[str, object] = {}

    def run() -> None:
        try:
            holder["libs"] = module.missing_cuda_libs()
        except Exception as exc:  # noqa: BLE001 - re-raised so the assertion names the failure
            holder["exc"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "missing_cuda_libs waited on ldd with no timeout"
    exc = holder.get("exc")
    if isinstance(exc, Exception):
        raise exc
    libs = holder["libs"]
    assert isinstance(libs, list)
    return libs


def _stop(pidfile: Path) -> None:
    if not pidfile.is_file():
        return
    text = pidfile.read_text(encoding="utf-8").strip()
    if not text:
        return
    try:
        os.kill(int(text), signal.SIGKILL)
    except ProcessLookupError:
        return
    with contextlib.suppress(ChildProcessError):
        os.waitpid(int(text), 0)


def test_a_hung_ldd_is_killed_and_the_check_fails_instead_of_hanging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_scorers: ModuleType
) -> None:
    pidfile = tmp_path / "ldd.pid"
    _install(tmp_path, monkeypatch, check_scorers, _hung_ldd(pidfile))
    try:
        assert _within(check_scorers, BOUND_S) == ["can't check: ldd timed out"]
        with pytest.raises(ChildProcessError):
            os.waitpid(int(pidfile.read_text(encoding="utf-8")), os.WNOHANG)
    finally:
        _stop(pidfile)


def test_a_child_that_survives_kill_is_not_waited_on_forever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_scorers: ModuleType
) -> None:
    """The wait after kill has its own timeout: an unkillable child (kill is a no-op here) must not hang the check."""
    pidfile = _install(tmp_path, monkeypatch, check_scorers, _hung_ldd(tmp_path / "ldd.pid"))
    monkeypatch.setattr(check_scorers.subprocess.Popen, "kill", lambda _self: None)
    try:
        assert _within(check_scorers, BOUND_S) == ["can't check: ldd timed out"]
        pid = int(pidfile.read_text(encoding="utf-8"))
        assert os.waitpid(pid, os.WNOHANG) == (0, 0)
    finally:
        _stop(pidfile)


def test_an_ldd_that_exits_non_zero_fails_the_check_instead_of_passing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_scorers: ModuleType
) -> None:
    """ldd can exit non-zero with no stdout (wrong arch, corrupt .so). Parsing that empty map would false-pass."""
    body = "#!/bin/sh\necho 'not a dynamic executable' >&2\nexit 1\n"
    _install(tmp_path, monkeypatch, check_scorers, body)
    libs = check_scorers.missing_cuda_libs()
    assert len(libs) == 1
    assert libs[0].startswith("can't check: ldd failed (rc=1, stderr=")


def test_libraries_ldd_cannot_find_are_still_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check_scorers: ModuleType
) -> None:
    body = "#!/bin/sh\necho 'libcuda.so.1 => not found'\necho 'libcudnn.so.9 => not found'\n"
    _install(tmp_path, monkeypatch, check_scorers, body)
    assert check_scorers.missing_cuda_libs() == ["libcudnn.so.9"]
