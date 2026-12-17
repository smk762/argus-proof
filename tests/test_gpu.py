"""GPU leases (argus-iris, #79): what proof leases, where the work goes, when it yields, and what a refusal does."""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
from argus_cortex.gpu import GpuLease, GpuLeaseRefused, GpuLeaseTimeout, NullCoordinator
from argus_cortex.gpu_broker import BrokerCoordinator
from argus_cortex.gpu_wire import load_tenant_manifest
from pnghelpers import make_png
from test_backends import FakeTransport, make_spec
from test_backends import models as models  # noqa: F401 - the fixture
from test_diffusers_backend import FakeRenderer

from argus_proof import gpu
from argus_proof.backends import ComfyUIBackend, DiffusersBackend
from argus_proof.backends.base import BackendError, BackendTimeout, make_dir_resolver
from argus_proof.backends.workflow import example_template
from argus_proof.models import ProgressEvent
from argus_proof.moderation import ModerationError, PolicyModerator

MANIFEST = Path(__file__).resolve().parent.parent / "gpu-tenant.yaml"


class Recording:
    """A coordinator that grants at once and records each lease, its outcome, and when it was held.

    *grants* are the leases handed out in order (the last repeats); *raises* fails every lease.
    """

    name = "broker"

    def __init__(self, grants: list[GpuLease] | None = None, raises: Exception | None = None) -> None:
        self.grants = grants or [GpuLease(via="broker")]
        self.raises = raises
        self.calls: list[dict] = []
        self.exits: list[type[BaseException] | None] = []
        self.held = False

    @contextlib.contextmanager
    def lease(self, **kw):
        assert not self.held, "leases must not nest"
        self.calls.append(kw)
        if self.raises is not None:
            raise self.raises
        grant = self.grants[min(len(self.calls), len(self.grants)) - 1]
        self.held = True
        try:
            yield grant
        except BaseException as exc:
            self.exits.append(type(exc))
            raise
        else:
            self.exits.append(None)
        finally:
            self.held = False

    def alease(self, **kw):  # pragma: no cover - proof leases from threads only
        raise NotImplementedError


def comfyui(models: Path, transport: FakeTransport, coordinator) -> ComfyUIBackend:  # noqa: ANN001
    return ComfyUIBackend(
        workflow_template=example_template(),
        resolve_model=make_dir_resolver(models),
        transport=transport,
        poll_interval=0,
        timeout=0.05,
        gpu_coordinator=coordinator,
    )


# --- the manifest and the figures ----------------------------------------------------------------------------


def test_the_manifest_validates_and_matches_the_lease_figures() -> None:
    manifest = load_tenant_manifest(MANIFEST)
    assert manifest.tenant == gpu.TENANT
    assert manifest.residents == ()  # the scorers free their models inside the lease: nothing stays loaded
    footprints = (
        gpu.GENERATE,
        gpu.GENERATE_LOCAL,
        gpu.SCORE,
        gpu.MODERATE_IMAGE,
        gpu.MODERATE_TEXT,
        gpu.SPEAK_XTTS,
        gpu.SPEAK_QWEN,
    )
    assert {k.kind for k in manifest.kinds} == {f.kind for f in footprints}
    for footprint in footprints:
        kind = manifest.kind_for(footprint.kind)
        assert kind is not None, footprint.kind
        assert (kind.target, kind.vram_mb, kind.model_mb) == (footprint.target, footprint.vram_mb, footprint.model_mb)
        assert kind.preemptible is footprint.preemptible
    for footprint in (gpu.GENERATE, gpu.GENERATE_LOCAL, gpu.SPEAK_XTTS, gpu.SPEAK_QWEN):
        assert manifest.kind_for(footprint.kind).priority == gpu.DEFAULT_PRIORITY == "batch"
        assert footprint.preemptible is True
    score = manifest.kind_for(gpu.SCORE.kind)
    assert (score.target, score.priority, score.preemptible) == ("in-process", gpu.SCORE_PRIORITY, False)
    assert gpu.SCORE_PRIORITY == "interactive" and gpu.SCORE.model_mb == 0
    for footprint in (gpu.MODERATE_IMAGE, gpu.MODERATE_TEXT):  # an in-process pass like scoring, freed inside it
        kind = manifest.kind_for(footprint.kind)
        assert (kind.target, kind.priority, kind.preemptible, kind.model_mb) == ("in-process", "interactive", False, 0)


def test_no_coordinator_configured_means_no_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARGUS_GPU_COORDINATOR", raising=False)
    monkeypatch.delenv("ARGUS_GPU_BROKER_URL", raising=False)
    assert isinstance(gpu.default_coordinator(), NullCoordinator)


def test_a_broker_url_alone_selects_iris_with_the_manifests_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    """No ARGUS_GPU_COORDINATOR, tenant or manifest path (argus-cortex 0.15): the URL picks the broker and the manifest
    is found in the working directory, as the image's /app."""
    monkeypatch.chdir(MANIFEST.parent)
    monkeypatch.setenv("ARGUS_GPU_BROKER_URL", "http://127.0.0.1:1")
    coordinator = gpu.default_coordinator()
    assert isinstance(coordinator, BrokerCoordinator)
    assert coordinator.tenant == gpu.TENANT
    assert coordinator.manifest == load_tenant_manifest(MANIFEST)


# --- comfyui -------------------------------------------------------------------------------------------------


def test_a_comfyui_run_holds_one_batch_lease_on_comfyui(models: Path, tmp_path: Path) -> None:
    coordinator = Recording()
    comfyui(models, FakeTransport(make_png()), coordinator).generate(make_spec([1, 2, 3]), tmp_path / "run")
    [call] = coordinator.calls
    assert call["caller"] == "run-42"
    assert (call["kind"], call["target"], call["priority"], call["preemptible"]) == (
        "generate",
        "comfyui",
        "batch",
        True,
    )
    assert (call["min_vram_mb"], call["model_mb"]) == (gpu.GENERATE.vram_mb, gpu.GENERATE.model_mb)
    assert call["constraints"] is None
    assert coordinator.exits == [None]


def test_a_missing_model_fails_before_any_lease(tmp_path: Path) -> None:
    coordinator = Recording()
    with pytest.raises(BackendError):
        comfyui(tmp_path, FakeTransport(make_png()), coordinator).generate(make_spec([1]), tmp_path / "run")
    assert coordinator.calls == []


def test_a_yield_releases_and_requeues_on_the_same_node(models: Path, tmp_path: Path) -> None:
    first = GpuLease(via="broker", node="dragon")
    second = GpuLease(via="broker", node="dragon")
    transport = FakeTransport(make_png())

    class YieldAfterFirstSeed(FakeTransport):
        def get_bytes(self, path: str) -> bytes:
            first._yield.set()  # the broker asks for the GPU back while seed 1 renders
            return transport.get_bytes(path)

    coordinator = Recording([first, second])
    result = comfyui(models, YieldAfterFirstSeed(make_png()), coordinator).generate(make_spec([1, 2, 3]), tmp_path)
    assert len(result.images) == 3
    assert len(coordinator.calls) == 2  # given back once, between seeds 1 and 2
    assert coordinator.calls[0]["constraints"] is None
    assert coordinator.calls[1]["constraints"].node == "dragon"  # pinned: the manifest hashed one node's models
    assert coordinator.exits == [None, None]


def test_the_run_goes_to_the_comfyui_the_grant_names(models: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    placed = FakeTransport(make_png(), version="0.9.9")
    configured = FakeTransport(make_png())
    backend = comfyui(models, configured, Recording([GpuLease(via="broker", base_url="http://dragon:8188/")]))
    seen: list[str] = []

    def transport_for(base_url):  # noqa: ANN001, ANN202
        seen.append(base_url)
        return placed

    monkeypatch.setattr(backend, "_transport_for", transport_for)
    result = backend.generate(make_spec([1, 2]), tmp_path)
    assert seen == ["http://dragon:8188/"] * 2
    assert len(placed.posts) == 2 and configured.posts == []
    assert result.manifest.engine_version == "0.9.9"  # the ComfyUI that rendered it


def test_a_grant_without_a_url_uses_the_configured_comfyui(models: Path, tmp_path: Path) -> None:
    configured = FakeTransport(make_png())
    backend = comfyui(models, configured, Recording())
    assert backend._transport_for(None) is configured
    assert backend._transport_for("http://dragon:8188") is backend._transport_for("http://dragon:8188/")
    with pytest.raises(BackendError, match="unusable ComfyUI URL"):
        backend._transport_for("file:///etc")


def test_a_failed_seed_is_reported_to_the_broker_as_failed(models: Path, tmp_path: Path) -> None:
    coordinator = Recording()
    with pytest.raises(BackendError):
        comfyui(models, FakeTransport(make_png(), ready=False), coordinator).generate(make_spec([1]), tmp_path)
    # A timeout, after its retry: still a BackendError, and reported as a failure (#100).
    assert coordinator.exits == [BackendTimeout]
    assert issubclass(BackendTimeout, BackendError)


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (GpuLeaseRefused("never fits"), "the GPU broker refused the lease: never fits"),
        (GpuLeaseTimeout("queue"), "no GPU lease in time: queue"),
    ],
)
def test_a_lease_failure_is_a_backend_error_that_says_so(models: Path, tmp_path: Path, exc, message) -> None:  # noqa: ANN001
    events: list[ProgressEvent] = []
    transport = FakeTransport(make_png())
    with pytest.raises(BackendError, match=message):
        comfyui(models, transport, Recording(raises=exc)).generate(make_spec([1]), tmp_path, events.append)
    assert transport.posts == []
    assert events[-1].type == "error" and events[-1].message == message


# --- diffusers -----------------------------------------------------------------------------------------------


def _diffusers(models: Path, coordinator) -> DiffusersBackend:  # noqa: ANN001
    return DiffusersBackend(
        resolve_model=make_dir_resolver(models), renderer=FakeRenderer(), gpu_coordinator=coordinator
    )


def test_a_diffusers_run_leases_in_process(models: Path, tmp_path: Path) -> None:
    coordinator = Recording()
    _diffusers(models, coordinator).generate(make_spec([1, 2]), tmp_path)
    [call] = coordinator.calls
    assert (call["kind"], call["target"], call["priority"]) == ("generate-local", "in-process", "batch")
    assert coordinator.exits == [None]


def test_a_diffusers_lease_failure_is_a_backend_error(models: Path, tmp_path: Path) -> None:
    with pytest.raises(BackendError, match="refused the lease"):
        _diffusers(models, Recording(raises=GpuLeaseRefused("no"))).generate(make_spec([1]), tmp_path)


def test_a_run_split_across_comfyui_versions_records_both(models: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    old = FakeTransport(make_png(), version="0.9.0")
    new = FakeTransport(make_png(), version="0.9.9")
    backend = comfyui(models, FakeTransport(make_png()), Recording())
    hosts = iter([old, new, new])
    monkeypatch.setattr(backend, "_transport_for", lambda base_url: next(hosts))
    result = backend.generate(make_spec([1, 2, 3]), tmp_path)
    assert result.manifest.engine_version == "0.9.0 + 0.9.9"  # not just the last host's


def test_a_host_is_asked_its_version_once_per_run(models: Path, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    class Flaky(FakeTransport):
        """Answers /system_stats once, then fails (as a host busy loading a checkpoint might)."""

        stats_calls = 0

        def get_json(self, path: str) -> dict:
            if path == "/system_stats":
                self.stats_calls += 1
                if self.stats_calls > 1:
                    raise BackendError("/system_stats timed out")
            return super().get_json(path)

    a = Flaky(make_png(), version="0.9.0")
    b = FakeTransport(make_png(), version="0.9.9")
    backend = comfyui(models, FakeTransport(make_png()), Recording())
    hosts = iter([a, b, a])
    monkeypatch.setattr(backend, "_transport_for", lambda base_url: next(hosts))
    result = backend.generate(make_spec([1, 2, 3]), tmp_path)
    assert result.manifest.engine_version == "0.9.0 + 0.9.9"  # no spurious "unknown" for a's second turn
    assert a.stats_calls == 1


# --- scoring -------------------------------------------------------------------------------------------------


class GpuScorer:
    """A scorer standing in for InsightFace/CLIP-IQA: it 'loads' a model on first score and records when it is freed."""

    metric = "aesthetic"
    uses_gpu = True

    def __init__(self, coordinator: Recording, available: bool = True) -> None:
        self.coordinator = coordinator
        self.available = available
        self.model: object | None = None
        self.scored_under_lease: list[bool] = []
        self.unloaded_under_lease: list[bool] = []

    def provenance(self):  # noqa: ANN201
        from argus_proof.models import ScorerProvenance

        return ScorerProvenance(name="gpu-fake", metric=self.metric)

    def is_available(self) -> bool:
        return self.available

    def score(self, image_path: Path, ctx) -> float:  # noqa: ANN001
        self.model = self.model or object()
        self.scored_under_lease.append(self.coordinator.held)
        return 0.9

    def unload(self) -> None:
        self.model = None
        self.unloaded_under_lease.append(self.coordinator.held)


def test_scoring_holds_one_interactive_score_lease_and_frees_the_models_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_evaluate import _generated_run

    import argus_proof.evaluate as evaluate

    coordinator = Recording()
    scorer = GpuScorer(coordinator)
    monkeypatch.setattr(evaluate, "default_scorers", lambda: [scorer])
    run_dir = _generated_run(tmp_path)
    manifest = evaluate.load_manifest(run_dir)
    report = evaluate.score_images(manifest, evaluate.discover_images(run_dir, manifest), gpu_coordinator=coordinator)
    [call] = coordinator.calls
    assert call["caller"] == "run-1"
    assert (call["kind"], call["target"], call["priority"], call["preemptible"]) == (
        "score",
        "in-process",
        "interactive",
        False,
    )
    assert (call["min_vram_mb"], call["model_mb"]) == (gpu.SCORE.vram_mb, 0)
    assert scorer.scored_under_lease == [True, True]  # every image scored inside the lease
    assert scorer.unloaded_under_lease == [True]  # freed before the lease went back
    assert scorer.model is None
    assert coordinator.exits == [None]
    assert [img.metrics.aesthetic for img in report.images] == [0.9, 0.9]


def test_a_batch_caller_leases_at_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_evaluate import _generated_run

    import argus_proof.evaluate as evaluate

    coordinator = Recording()
    monkeypatch.setattr(evaluate, "default_scorers", lambda: [GpuScorer(coordinator)])
    run_dir = _generated_run(tmp_path)
    manifest = evaluate.load_manifest(run_dir)
    evaluate.score_images(
        manifest, evaluate.discover_images(run_dir, manifest), gpu_coordinator=coordinator, priority="batch"
    )
    assert [c["priority"] for c in coordinator.calls] == ["batch"]


def test_no_gpu_scorer_available_takes_no_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_evaluate import _generated_run

    import argus_proof.evaluate as evaluate
    from argus_proof.scoring.scorers import SafetyScorer

    coordinator = Recording()
    unavailable = GpuScorer(coordinator, available=False)
    # The thin image: no learned scorer installed, safety is an HTTP service. Nothing to lease a GPU for.
    monkeypatch.setattr(evaluate, "default_scorers", lambda: [unavailable, SafetyScorer()])
    run_dir = _generated_run(tmp_path)
    manifest = evaluate.load_manifest(run_dir)
    evaluate.score_images(manifest, evaluate.discover_images(run_dir, manifest), gpu_coordinator=coordinator)
    assert coordinator.calls == []
    assert unavailable.unloaded_under_lease == [False]  # still freed, outside any lease


def test_a_refused_score_lease_is_an_evaluate_error_and_scores_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_evaluate import _generated_run

    import argus_proof.evaluate as evaluate

    coordinator = Recording(raises=GpuLeaseRefused("no GPU has 3500 MiB free"))
    scorer = GpuScorer(coordinator)
    monkeypatch.setattr(evaluate, "default_scorers", lambda: [scorer])
    run_dir = _generated_run(tmp_path)
    manifest = evaluate.load_manifest(run_dir)
    with pytest.raises(evaluate.EvaluateError, match="the GPU broker refused the lease"):
        evaluate.score_images(manifest, evaluate.discover_images(run_dir, manifest), gpu_coordinator=coordinator)
    assert scorer.scored_under_lease == []


def test_a_failed_scoring_pass_frees_the_models_and_reports_the_lease_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_evaluate import _generated_run

    import argus_proof.evaluate as evaluate

    coordinator = Recording()
    scorer = GpuScorer(coordinator)

    def boom(image_path: Path, ctx) -> float:  # noqa: ANN001
        raise RuntimeError("CUDA out of memory")

    scorer.score = boom  # type: ignore[method-assign]
    monkeypatch.setattr(evaluate, "default_scorers", lambda: [scorer])
    run_dir = _generated_run(tmp_path)
    manifest = evaluate.load_manifest(run_dir)
    with pytest.raises(RuntimeError, match="out of memory"):
        evaluate.score_images(manifest, evaluate.discover_images(run_dir, manifest), gpu_coordinator=coordinator)
    assert scorer.unloaded_under_lease == [True]
    assert coordinator.exits == [RuntimeError]  # the broker sees a failed lease, not ok


def test_an_error_inside_the_scoring_work_is_not_read_as_a_lease_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from argus_cortex.gpu_broker import BrokerError
    from test_evaluate import _generated_run

    import argus_proof.evaluate as evaluate

    coordinator = Recording()
    scorer = GpuScorer(coordinator)

    def boom(image_path: Path, ctx) -> float:  # noqa: ANN001
        raise BrokerError("a scorer's own service call failed")  # a LEASE_ERRORS type, but not from the lease

    scorer.score = boom  # type: ignore[method-assign]
    monkeypatch.setattr(evaluate, "default_scorers", lambda: [scorer])
    run_dir = _generated_run(tmp_path)
    manifest = evaluate.load_manifest(run_dir)
    with pytest.raises(BrokerError, match="own service call") as info:
        evaluate.score_images(manifest, evaluate.discover_images(run_dir, manifest), gpu_coordinator=coordinator)
    assert not isinstance(info.value, evaluate.GpuUnavailable)
    assert scorer.unloaded_under_lease == [True]
    assert coordinator.exits == [BrokerError]


def test_run_stream_scores_under_a_batch_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fakebackend import FakeBackend
    from fastapi.testclient import TestClient

    import argus_proof.evaluate as evaluate
    from argus_proof.server import create_app

    coordinator = Recording()
    monkeypatch.setattr(evaluate, "backend_from_env", lambda *a, **k: FakeBackend())
    monkeypatch.setattr(evaluate, "default_scorers", lambda: [GpuScorer(coordinator)])
    monkeypatch.setattr(gpu, "default_coordinator", lambda: coordinator)
    client = TestClient(
        create_app(open_without_token=True, reports_dir=str(tmp_path / "reports"), runs_dir=str(tmp_path / "runs"))
    )
    resp = client.post(
        "/run/stream",
        json={"lora": "subject.safetensors", "base_checkpoint": "sdxl.safetensors", "prompt": "p", "seeds": [1]},
    )
    assert resp.status_code == 200 and '"complete"' in resp.text, resp.text
    assert [(c["kind"], c["priority"]) for c in coordinator.calls] == [("score", "batch")]


def test_release_models_unloads_each_scorer() -> None:
    from argus_proof.scoring.scorers import IdentityScorer, clip_score_scorer
    from argus_proof.scoring.scorers._util import release_models
    from argus_proof.scoring.scorers.identity import InsightFaceEmbedder

    embedder = InsightFaceEmbedder()
    embedder._app = object()
    clip = clip_score_scorer()
    clip.model._metric = object()
    release_models([IdentityScorer(embedder=embedder), clip, object()])  # object(): a scorer with no unload()
    assert embedder._app is None and clip.model._metric is None


# --- policy moderation (#178) ----------------------------------------------------------------------------------


class GpuGuard:
    """A detector standing in for Llama Guard: it 'loads' a model on first call and records when it is freed."""

    name = "guard-fake"
    version = "1"

    def __init__(self, coordinator: Recording, *, uses_gpu: bool = True, fail: bool = False) -> None:
        self.coordinator = coordinator
        self.uses_gpu = uses_gpu
        self.fail = fail
        self.model: object | None = None
        self.called_under_lease: list[bool] = []
        self.unloaded_under_lease: list[bool] = []

    def is_available(self) -> bool:
        return True

    def _call(self) -> dict:
        self.model = self.model or object()
        self.called_under_lease.append(self.coordinator.held)
        if self.fail:
            raise ModerationError("CUDA out of memory loading the Guard model")
        return {"violence": 0.1}

    def moderate_image(self, image_path: Path) -> dict:
        return self._call()

    def moderate_text(self, text: str) -> dict:
        return self._call()

    def unload(self) -> None:
        self.model = None
        self.unloaded_under_lease.append(self.coordinator.held)


@pytest.mark.parametrize(("side", "footprint"), [("output", gpu.MODERATE_IMAGE), ("input", gpu.MODERATE_TEXT)])
def test_gpu_moderation_holds_one_lease_and_frees_the_model_inside_it(side: str, footprint: gpu.Footprint) -> None:
    coordinator = Recording()
    guard = GpuGuard(coordinator)
    moderator = PolicyModerator([guard], [guard], gpu_coordinator=coordinator, caller="run-1")
    if side == "output":
        scores = moderator.moderate_images([Path("a.png"), Path("b.png")])
    else:
        scores = moderator.moderate_texts(["a prompt", "a caption"])
    assert scores == [{"violence": 0.1}, {"violence": 0.1}]
    [call] = coordinator.calls  # one lease for the whole pass
    assert (call["kind"], call["target"], call["caller"], call["priority"], call["preemptible"]) == (
        footprint.kind,
        "in-process",
        "run-1",
        "interactive",
        False,
    )
    assert (call["min_vram_mb"], call["model_mb"]) == (footprint.vram_mb, 0)
    assert guard.called_under_lease == [True, True]
    assert guard.unloaded_under_lease == [True]  # freed before the lease went back
    assert guard.model is None
    assert coordinator.exits == [None]


def test_a_failed_moderation_pass_frees_the_model_and_reports_the_lease_failed() -> None:
    coordinator = Recording()
    guard = GpuGuard(coordinator, fail=True)
    with pytest.raises(ModerationError, match="out of memory"):
        PolicyModerator([guard], gpu_coordinator=coordinator).moderate_images([Path("a.png")])
    assert guard.unloaded_under_lease == [True]
    assert coordinator.exits == [ModerationError]  # the broker sees a failed lease, not ok


def test_a_refused_moderation_lease_is_a_moderation_error_and_nothing_loads() -> None:
    coordinator = Recording(raises=GpuLeaseRefused("the card is busy"))
    guard = GpuGuard(coordinator)
    with pytest.raises(ModerationError, match="refused the lease"):
        PolicyModerator([guard], gpu_coordinator=coordinator).moderate_images([Path("a.png")])
    assert guard.called_under_lease == []


def test_moderation_off_the_gpu_takes_no_lease() -> None:
    coordinator = Recording()
    guard = GpuGuard(coordinator, uses_gpu=False)
    PolicyModerator(text_detectors=[guard], gpu_coordinator=coordinator).moderate_texts(["a prompt"])
    assert coordinator.calls == []
    assert guard.unloaded_under_lease == [False]  # still freed: nothing stays loaded


def test_llama_guard_needs_a_lease_only_when_it_would_load_onto_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    import argus_cortex.backends as backends

    from argus_proof.moderation import LlamaGuardImageDetector

    guard = LlamaGuardImageDetector(device="auto")
    monkeypatch.setattr(type(guard), "is_available", lambda self: True)
    monkeypatch.setattr(backends, "resolve_device", lambda device: "cuda")
    assert guard.uses_gpu is True
    monkeypatch.setattr(backends, "resolve_device", lambda device: "cpu")
    assert guard.uses_gpu is False
    monkeypatch.setattr(type(guard), "is_available", lambda self: False)
    assert guard.uses_gpu is False
    guard._model, guard._processor = object(), object()
    guard.unload()
    assert (guard._model, guard._processor) == (None, None)
