from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from argus_cortex.numeric import clamp01
from PIL import Image
from test_scoring import manifest

from argus_proof.models import GeneratedImage
from argus_proof.scoring import score_run
from argus_proof.scoring.scorers._util import module_available, phash_of

# --------------------------------------------------------------------------
# clamp01 (argus_cortex.numeric), called the way the scorers call it
# --------------------------------------------------------------------------


def test_clamp01_clamps_finite() -> None:
    assert clamp01(0.5, pass_non_finite=True) == 0.5
    assert clamp01(1.5, pass_non_finite=True) == 1.0
    assert clamp01(-0.2, pass_non_finite=True) == 0.0


def test_clamp01_passes_non_finite_through() -> None:
    # crucially NOT 1.0 — a naive max(0,min(1,nan)) would return 1.0 (a perfect score)
    assert math.isnan(clamp01(float("nan"), pass_non_finite=True))
    assert clamp01(float("inf"), pass_non_finite=True) == float("inf")
    assert clamp01(float("-inf"), pass_non_finite=True) == float("-inf")


# --------------------------------------------------------------------------
# module_available
# --------------------------------------------------------------------------


def test_hf_cached_file_returns_none_for_an_invalid_repo_id(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    class HFValidationError(ValueError):
        pass

    def try_to_load_from_cache(model: str, filename: str, revision: str | None = None) -> str:
        raise HFValidationError(f"{model} is not a repo id ({filename}, {revision})")

    hub = ModuleType("huggingface_hub")
    hub.try_to_load_from_cache = try_to_load_from_cache  # type: ignore[attr-defined]
    errors = ModuleType("huggingface_hub.errors")
    errors.HFValidationError = HFValidationError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    monkeypatch.setattr("argus_proof.scoring.scorers._util.module_available", lambda *_names: True)

    from argus_proof.scoring.scorers._util import hf_cached_file

    assert hf_cached_file("/no/such/checkpoint", ["model.safetensors"]) is None
    assert hf_cached_file("org/name/extra", ["model.safetensors"]) is None
    assert hf_cached_file("../weights", ["model.safetensors"]) is None


def test_module_available() -> None:
    assert module_available("math", "json") is True
    assert module_available("definitely_not_a_module_xyz") is False
    assert module_available("math", "definitely_not_a_module_xyz") is False


# --------------------------------------------------------------------------
# phash_of cache
# --------------------------------------------------------------------------


def test_phash_of_is_cached(tmp_path: Path) -> None:
    p = tmp_path / "a.png"
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(p)
    first = phash_of(str(p), 8)
    second = phash_of(str(p), 8)
    assert first is second  # cache hit returns the same object


# --------------------------------------------------------------------------
# orchestrator guards (via the base branch)
# --------------------------------------------------------------------------


class _Fake:
    def __init__(self, metric: str, value: float) -> None:
        self.metric = metric
        self._value = value

    def provenance(self):  # noqa: ANN202
        from argus_proof.models import ScorerProvenance

        return ScorerProvenance(name=f"fake-{self.metric}", metric=self.metric)

    def is_available(self) -> bool:
        return True

    def score(self, image_path: Path, ctx) -> float:  # noqa: ANN001
        return self._value


def _img() -> GeneratedImage:
    return GeneratedImage(image_id="run-1-1", run_id="run-1", seed=1, path="run-1-1.png", width=64, height=64)


def test_duplicate_metric_scorers_rejected() -> None:
    with pytest.raises(ValueError, match="both target metric"):
        score_run(manifest(), [_img()], scorers=[_Fake("aesthetic", 0.9), _Fake("aesthetic", 0.1)])


def test_orchestrator_rejects_nan_score() -> None:
    # A NaN reaching the orchestrator (not pre-clamped to 1.0) is refused loudly.
    with pytest.raises(ValueError, match=r"normalised to \[0, 1\]"):
        score_run(manifest(), [_img()], scorers=[_Fake("aesthetic", float("nan"))])


# --------------------------------------------------------------------------
# scorer_url
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad_url", ["", "   ", "localhost:8080", "htp://localhost:8080", "http://"])
def test_scorer_url_rejects_malformed_explicit_base_url(bad_url: str) -> None:
    from argus_cortex.peers import PeerRefused

    from argus_proof.scoring.scorers._util import scorer_url
    from argus_proof.scoring.scorers.pose import PUPPET_PEER, PUPPET_URL

    with pytest.raises(PeerRefused):
        scorer_url(bad_url, PUPPET_PEER, PUPPET_URL)


def test_scorer_url_accepts_valid_explicit_base_url() -> None:
    from argus_proof.scoring.scorers._util import scorer_url
    from argus_proof.scoring.scorers.pose import PUPPET_PEER, PUPPET_URL

    assert scorer_url("  https://localhost:8080/api  ", PUPPET_PEER, PUPPET_URL) == "https://localhost:8080/api"
