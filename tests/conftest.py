from __future__ import annotations

import os
from typing import Any

import fastapi.testclient as _fastapi_testclient
import pytest
from hypothesis import settings as _hyp

# The server refuses a DNS Host (ADR 0021). Starlette's default Host, "testserver", is one; a test that needs a name
# passes base_url or a Host header itself.
_TestClient = _fastapi_testclient.TestClient


class _LoopbackTestClient(_TestClient):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("base_url", "http://127.0.0.1")
        super().__init__(*args, **kwargs)


_fastapi_testclient.TestClient = _LoopbackTestClient  # type: ignore[misc]

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a
# green one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts
# (thousands of examples per test) when the gate, the verdict roll-up, the archive or a parser changes.
_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))

# Every service URL proof resolves through argus-cortex's peers: its own variable, then the suite-wide one.
PEER_VARIABLES = (
    "PROOF_NUDENET_URL",
    "PROOF_PUPPET_URL",
    "PROOF_ECHO_URL",
    "COMFYUI_BASE_URL",
    "A1111_BASE_URL",
    "ARGUS_NUDENET_URL",
    "ARGUS_PUPPET_URL",
    "ARGUS_XTTS_URL",
    "ARGUS_TTS_URL",
    "ARGUS_COMFYUI_URL",
    "ARGUS_A1111_URL",
    # Not a URL, but read the same way (#170): a developer's echo admin token never reaches a test's fake echo.
    "PROOF_ECHO_ADMIN_TOKEN",
    "ARGUS_ECHO_ADMIN_TOKEN",
    # Proof's own service token (cortex ADR-0012) would close the write routes under test; tests set it explicitly.
    "ARGUS_PROOF_API_TOKEN",
)


@pytest.fixture(autouse=True)
def _no_suite_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's suite file (~/.config/argus/suite.env) is never read: it would configure peers and the broker."""
    monkeypatch.setenv("ARGUS_ENV_FILE", "off")


@pytest.fixture(autouse=True)
def _no_real_peers(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches a real service: a developer's PROOF_PUPPET_URL or ARGUS_NUDENET_URL would otherwise turn on
    the pose pass or the safety scorer."""
    for name in PEER_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_real_broker(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches a real argus-iris: since argus-cortex 0.15 a broker URL alone selects the broker."""
    for name in ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_BROKER_URL", "ARGUS_GPU_TENANT", "ARGUS_GPU_TENANT_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
