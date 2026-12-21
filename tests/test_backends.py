from __future__ import annotations

from pathlib import Path

import pytest
from argus_cortex.hashing import sha256_file
from pnghelpers import make_png

import argus_proof
from argus_proof.backends import ComfyUIBackend, GenBackend, GenResult, get_backend
from argus_proof.backends.base import BackendError, BackendTimeout, make_dir_resolver
from argus_proof.backends.workflow import example_template
from argus_proof.models import (
    PROOF_VERSION,
    LoRASpec,
    ProgressEvent,
    RunManifest,
    RunSpec,
    SamplingParams,
)

# --------------------------------------------------------------------------
# registry + resolver
# --------------------------------------------------------------------------


def test_get_backend_constructs_comfyui() -> None:
    backend = get_backend("comfyui", workflow_template=example_template(), resolve_model=lambda n: Path(n))
    assert isinstance(backend, ComfyUIBackend)
    assert isinstance(backend, GenBackend)  # satisfies the protocol
    assert backend.capabilities().name == "comfyui"


def test_comfyui_picks_the_template_by_checkpoint_family() -> None:
    from argus_proof.backends.workflow import packaged_templates

    flux = packaged_templates()["flux"]
    backend = get_backend(
        "comfyui", workflow_template=example_template(), family_templates={"Flux": flux}, resolve_model=Path
    )
    assert backend.template_for("flux/flux1-dev.safetensors") is flux
    assert backend.template_for("sdxl/base.safetensors") is backend.template
    assert backend.template_for("base.safetensors") is backend.template


def test_backend_from_env_uses_packaged_family_templates_unless_overridden(monkeypatch, tmp_path: Path) -> None:  # noqa: ANN001
    import json

    from argus_proof.evaluate import backend_from_env

    monkeypatch.setenv("PROOF_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("PROOF_WORKFLOW_TEMPLATE", raising=False)
    backend = backend_from_env("comfyui")
    assert "FluxGuidance" in json.dumps(backend.template_for("flux/f.safetensors"))
    assert "FluxGuidance" not in json.dumps(backend.template_for("sdxl/b.safetensors"))

    # an explicit template applies to every family
    custom = tmp_path / "mine.json"
    custom.write_text(json.dumps(example_template()), encoding="utf-8")
    backend = backend_from_env("comfyui", workflow_template=custom)
    assert backend.template_for("flux/f.safetensors") is backend.template


def test_get_backend_unknown_raises() -> None:
    with pytest.raises(BackendError, match="unknown generation backend"):
        get_backend("midjourney")


def test_dir_resolver_finds_by_relative_path_and_basename(tmp_path: Path) -> None:
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "loras").mkdir()
    ckpt = tmp_path / "checkpoints" / "base.safetensors"
    lora = tmp_path / "loras" / "subject.safetensors"
    ckpt.write_bytes(b"ckpt")
    lora.write_bytes(b"lora")
    resolve = make_dir_resolver(tmp_path)
    assert resolve("checkpoints/base.safetensors") == ckpt  # relative path
    assert resolve("subject.safetensors") == lora  # basename fallback


def test_dir_resolver_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        make_dir_resolver(tmp_path)("nope.safetensors")


# --------------------------------------------------------------------------
# ComfyUI backend end-to-end (fake transport)
# --------------------------------------------------------------------------


class FakeTransport:
    """A ComfyUI HTTP stand-in: accepts prompts, reports them done, serves PNGs."""

    def __init__(self, png: bytes, version: str = "0.3.4", ready: bool = True) -> None:
        self.png = png
        self.version = version
        self.ready = ready
        self.posts: list[dict] = []
        self.cancels: list[tuple[str, dict]] = []
        self._n = 0

    def post_json(self, path: str, payload: dict) -> dict:
        if path in ("/queue", "/interrupt"):
            self.cancels.append((path, payload))
            return {}
        assert path == "/prompt"
        self.posts.append(payload)
        self._n += 1
        return {"prompt_id": f"pid-{self._n}", "node_errors": {}}

    def get_json(self, path: str) -> dict:
        if path == "/system_stats":
            return {"system": {"comfyui_version": self.version}}
        if path.startswith("/history/"):
            pid = path.rsplit("/", 1)[1]
            if not self.ready:
                return {}
            return {
                pid: {
                    "status": {"status_str": "success", "completed": True},
                    "outputs": {"9": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}},
                }
            }
        raise AssertionError(f"unexpected GET {path}")

    def get_bytes(self, path: str) -> bytes:
        assert path.startswith("/view?")
        return self.png


@pytest.fixture
def models(tmp_path: Path) -> Path:
    root = tmp_path / "models"
    (root / "checkpoints").mkdir(parents=True)
    (root / "loras").mkdir(parents=True)
    (root / "checkpoints" / "base.safetensors").write_bytes(b"the-checkpoint-bytes")
    (root / "loras" / "subject.safetensors").write_bytes(b"the-lora-bytes")
    return root


def make_spec(seeds: list[int]) -> RunSpec:
    return RunSpec(
        run_id="run-42",
        base_checkpoint="base.safetensors",
        loras=[LoRASpec(name="subject.safetensors", weight=0.75)],
        sampling=SamplingParams(
            sampler="dpmpp_2m", scheduler="karras", steps=25, cfg=7.0, clip_skip=2, width=64, height=48
        ),
        prompt="a photo of sks person",
        negative_prompt="blurry",
        seeds=seeds,
        source_manifest="/exports/run/manifest.jsonl",
        source_manifest_version="2.0",
        training_run_id="forge-xyz",
    )


def build_backend(models: Path, transport: FakeTransport) -> ComfyUIBackend:
    return ComfyUIBackend(
        workflow_template=example_template(),
        resolve_model=make_dir_resolver(models),
        transport=transport,
        poll_interval=0,
    )


def test_generate_produces_image_per_seed(models: Path, tmp_path: Path) -> None:
    png = make_png(width=64, height=48, text={"prompt": '{"seed": 1}'})
    backend = build_backend(models, FakeTransport(png))
    out = tmp_path / "run"

    result = backend.generate(make_spec([1, 2, 3]), out)

    assert isinstance(result, GenResult)
    assert len(result.images) == 3
    for img in result.images:
        assert Path(img.path).is_file()
        assert (img.width, img.height) == (64, 48)
        assert img.pnginfo["prompt"] == '{"seed": 1}'
        assert img.run_id == "run-42"
    assert {img.seed for img in result.images} == {1, 2, 3}
    assert {img.image_id for img in result.images} == {"run-42-1", "run-42-2", "run-42-3"}


def test_manifest_pins_files_by_sha256_and_reconstructs_run(models: Path, tmp_path: Path) -> None:
    backend = build_backend(models, FakeTransport(make_png()))
    out = tmp_path / "run"

    manifest = backend.generate(make_spec([7, 8]), out).manifest

    assert manifest.proof_version == PROOF_VERSION
    assert manifest.proof_release == argus_proof.__version__  # the release, beside the wire (#164)
    assert manifest.engine == "comfyui"
    assert manifest.engine_version == "0.3.4"
    assert manifest.base_checkpoint.sha256 == sha256_file(models / "checkpoints" / "base.safetensors")
    assert manifest.loras[0].sha256 == sha256_file(models / "loras" / "subject.safetensors")
    assert manifest.loras[0].weight == 0.75
    assert manifest.seeds == [7, 8]
    assert manifest.training_run_id == "forge-xyz"

    # The manifest is written to the run dir and round-trips exactly.
    written = RunManifest.model_validate_json((out / "manifest.json").read_text())
    assert written == manifest


def test_seed_is_injected_into_each_submitted_graph(models: Path, tmp_path: Path) -> None:
    transport = FakeTransport(make_png())
    build_backend(models, transport).generate(make_spec([100, 200]), tmp_path / "run")

    submitted_seeds = [
        next(n["inputs"]["seed"] for n in post["prompt"].values() if n["class_type"] == "KSampler")
        for post in transport.posts
    ]
    assert submitted_seeds == [100, 200]
    assert all(post["client_id"] == "argus-proof" for post in transport.posts)


def test_progress_events_streamed(models: Path, tmp_path: Path) -> None:
    events: list[ProgressEvent] = []
    build_backend(models, FakeTransport(make_png())).generate(make_spec([1, 2]), tmp_path / "run", events.append)

    types = [e.type for e in events]
    assert types[0] == "start"
    assert types[-1] == "done"
    assert types.count("image") == 2
    assert events[0].total == 2
    assert events[-1].completed == 2


def test_node_errors_raise_and_emit_error_event(models: Path, tmp_path: Path) -> None:
    class Rejecting(FakeTransport):
        def post_json(self, path: str, payload: dict) -> dict:
            return {"prompt_id": "pid-1", "node_errors": {"3": "bad sampler"}}

    events: list[ProgressEvent] = []
    backend = build_backend(models, Rejecting(make_png()))
    with pytest.raises(BackendError, match="rejected the workflow"):
        backend.generate(make_spec([1]), tmp_path / "run", events.append)
    assert events[-1].type == "error"


def test_run_that_never_finishes_times_out(models: Path, tmp_path: Path) -> None:
    backend = ComfyUIBackend(
        workflow_template=example_template(),
        resolve_model=make_dir_resolver(models),
        transport=FakeTransport(make_png(), ready=False),
        poll_interval=0,
        timeout=0,
    )
    with pytest.raises(BackendError, match="did not finish"):
        backend.generate(make_spec([1]), tmp_path / "run")


def test_a_timed_out_seed_is_cancelled_and_retried_once(models: Path, tmp_path: Path) -> None:
    class StallsOnce(FakeTransport):
        """The first submission never finishes; the resubmission does (#100)."""

        def get_json(self, path: str) -> dict:
            if path == "/history/pid-1":
                return {}
            return super().get_json(path)

    transport = StallsOnce(make_png())
    backend = ComfyUIBackend(
        workflow_template=example_template(),
        resolve_model=make_dir_resolver(models),
        transport=transport,
        poll_interval=0,
        timeout=0,
    )
    result = backend.generate(make_spec([5]), tmp_path / "run")

    assert [img.image_id for img in result.images] == ["run-42-5"]
    assert len(transport.posts) == 2  # submitted, timed out, resubmitted
    assert transport.cancels == [("/queue", {"delete": ["pid-1"]}), ("/interrupt", {"prompt_id": "pid-1"})]
    assert (tmp_path / "run" / "manifest.json").is_file()


def test_a_seed_that_times_out_on_every_attempt_fails(models: Path, tmp_path: Path) -> None:
    transport = FakeTransport(make_png(), ready=False)
    backend = ComfyUIBackend(
        workflow_template=example_template(),
        resolve_model=make_dir_resolver(models),
        transport=transport,
        poll_interval=0,
        timeout=0,
        seed_retries=2,
    )
    with pytest.raises(BackendTimeout, match="did not finish"):
        backend.generate(make_spec([1]), tmp_path / "run")
    assert len(transport.posts) == 3
    assert [path for path, _ in transport.cancels].count("/queue") == 3
    assert not (tmp_path / "run" / "manifest.json").exists()


def test_a_rejected_workflow_is_not_retried(models: Path, tmp_path: Path) -> None:
    class Rejecting(FakeTransport):
        def post_json(self, path: str, payload: dict) -> dict:
            self.posts.append(payload)
            return {"prompt_id": "pid-1", "node_errors": {"3": "bad sampler"}}

    transport = Rejecting(make_png())
    with pytest.raises(BackendError, match="rejected the workflow"):
        build_backend(models, transport).generate(make_spec([1]), tmp_path / "run")
    assert len(transport.posts) == 1


def test_missing_model_fails_fast_before_generating_with_error_event(tmp_path: Path) -> None:
    transport = FakeTransport(make_png())
    backend = ComfyUIBackend(
        workflow_template=example_template(),
        resolve_model=make_dir_resolver(tmp_path),  # empty dir -> can't resolve/hash
        transport=transport,
        poll_interval=0,
    )
    events: list[ProgressEvent] = []
    with pytest.raises(BackendError, match="cannot hash"):
        backend.generate(make_spec([1, 2]), tmp_path / "run", events.append)
    # Fails during the upfront manifest build: no /prompt submitted, error event emitted.
    assert transport.posts == []
    assert events[-1].type == "error"


def test_completed_run_with_no_outputs_is_a_no_images_error_not_a_timeout(models: Path, tmp_path: Path) -> None:
    class NoOutputs(FakeTransport):
        def get_json(self, path: str) -> dict:
            if path.startswith("/history/"):
                pid = path.rsplit("/", 1)[1]
                return {pid: {"status": {"status_str": "success", "completed": True}, "outputs": {}}}
            return super().get_json(path)

    backend = build_backend(models, NoOutputs(make_png()))
    with pytest.raises(BackendError, match="produced no images"):
        backend.generate(make_spec([1]), tmp_path / "run")


def test_resolver_matches_filenames_with_glob_metacharacters(tmp_path: Path) -> None:
    (tmp_path / "loras").mkdir()
    weird = tmp_path / "loras" / "subject[v2].safetensors"
    weird.write_bytes(b"x")
    assert make_dir_resolver(tmp_path)("subject[v2].safetensors") == weird


# --------------------------------------------------------------------------
# Flux's text encoders + VAE are pinned by SHA256 (issue #77)
# --------------------------------------------------------------------------


@pytest.fixture
def flux_models(tmp_path: Path) -> Path:
    root = tmp_path / "flux-models"
    for rel, data in {
        "checkpoints/flux/flux1-dev.safetensors": b"flux-transformer",
        "loras/subject.safetensors": b"the-lora-bytes",
        "clip/t5xxl_fp8_e4m3fn.safetensors": b"t5-fp8",
        "clip/clip_l.safetensors": b"clip-l",
        "vae/ae.safetensors": b"ae",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def _flux_backend(models: Path, transport: FakeTransport) -> ComfyUIBackend:
    from argus_proof.backends.workflow import packaged_templates

    return ComfyUIBackend(
        workflow_template=example_template(),
        family_templates=packaged_templates(),
        resolve_model=make_dir_resolver(models),
        transport=transport,
        poll_interval=0,
    )


def _flux_spec(**overrides) -> RunSpec:
    from argus_proof.backends.workflow import model_defaults

    spec = make_spec([1]).model_copy(
        update={
            "base_checkpoint": "flux/flux1-dev.safetensors",
            "negative_prompt": "",
            "sampling": SamplingParams(
                sampler="euler", scheduler="simple", steps=4, cfg=1.0, guidance=3.5, width=64, height=64
            ),
            **model_defaults("flux/flux1-dev.safetensors"),
        }
    )
    return spec.model_copy(update=overrides)


def test_a_flux_manifest_pins_its_text_encoders_and_vae(flux_models: Path, tmp_path: Path) -> None:
    manifest = _flux_backend(flux_models, FakeTransport(make_png())).generate(_flux_spec(), tmp_path / "a").manifest
    assert [(te.name, te.sha256) for te in manifest.text_encoders] == [
        ("t5xxl_fp8_e4m3fn.safetensors", sha256_file(flux_models / "clip" / "t5xxl_fp8_e4m3fn.safetensors")),
        ("clip_l.safetensors", sha256_file(flux_models / "clip" / "clip_l.safetensors")),
    ]
    assert manifest.vae is not None
    assert manifest.vae.sha256 == sha256_file(flux_models / "vae" / "ae.safetensors")

    # Swap the T5 on disk (fp8 -> another build under the same name): the manifest changes.
    (flux_models / "clip" / "t5xxl_fp8_e4m3fn.safetensors").write_bytes(b"t5-fp16-renamed")
    again = _flux_backend(flux_models, FakeTransport(make_png())).generate(_flux_spec(), tmp_path / "b").manifest
    assert again.text_encoders[0].sha256 != manifest.text_encoders[0].sha256


@pytest.mark.parametrize(
    "encoders",
    [
        [],
        ["t5xxl_fp8_e4m3fn.safetensors"],
        ["t5xxl_fp8_e4m3fn.safetensors", "clip_l.safetensors", "clip_l.safetensors"],
    ],
)
def test_a_slot_spec_mismatch_is_refused_before_generation(flux_models: Path, tmp_path: Path, encoders) -> None:  # noqa: ANN001
    transport = FakeTransport(make_png())
    with pytest.raises(BackendError, match="text encoder"):
        _flux_backend(flux_models, transport).generate(_flux_spec(text_encoders=encoders), tmp_path)
    assert transport.posts == []


def test_a_missing_text_encoder_fails_fast(flux_models: Path, tmp_path: Path) -> None:
    (flux_models / "clip" / "clip_l.safetensors").unlink()
    transport = FakeTransport(make_png())
    with pytest.raises(BackendError, match="clip_l.safetensors"):
        _flux_backend(flux_models, transport).generate(_flux_spec(), tmp_path)
    assert transport.posts == []


@pytest.mark.parametrize("name", ["/etc/passwd", "../outside.safetensors", "sub/../../outside.safetensors", "C:\\x"])
def test_the_dir_resolver_refuses_a_name_that_escapes_the_root(tmp_path: Path, name: str) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (tmp_path / "outside.safetensors").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="escapes the model root"):
        make_dir_resolver(root)(name)


def test_the_dir_resolver_follows_a_symlinked_model_inside_the_root(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (tmp_path / "shared.safetensors").write_bytes(b"x")
    (root / "base.safetensors").symlink_to(tmp_path / "shared.safetensors")
    assert make_dir_resolver(root)("base.safetensors") == root / "base.safetensors"
