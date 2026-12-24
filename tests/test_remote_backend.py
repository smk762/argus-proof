from __future__ import annotations

import base64
from pathlib import Path

import pytest
from pnghelpers import make_png

from argus_proof.backends import GenBackend, RemoteBackend, get_backend
from argus_proof.backends.base import BackendError
from argus_proof.models import ModelRef, RunManifest, RunSpec, SamplingParams


def _spec(seeds: list[int]) -> RunSpec:
    return RunSpec(
        run_id="run-1",
        base_checkpoint="base.safetensors",
        sampling=SamplingParams(
            sampler="euler", scheduler="normal", steps=4, cfg=7.0, clip_skip=1, width=64, height=64
        ),
        prompt="a photo of sks person",
        seeds=seeds,
    )


def _manifest_json(run_id: str = "run-1") -> dict:
    return RunManifest(
        run_id=run_id,
        base_checkpoint=ModelRef(name="base.safetensors", sha256="a" * 64),
        sampling=SamplingParams(
            sampler="euler", scheduler="normal", steps=4, cfg=7.0, clip_skip=1, width=64, height=64
        ),
        prompt="a photo of sks person",
        seeds=[1],
        engine="remote-svc",
        engine_version="svc-2.0",
    ).model_dump(mode="json")


class FakeTransport:
    """A hosted proof-gen endpoint that returns a manifest + base64 images."""

    def __init__(self, *, manifest: dict | None = None, images: list[dict] | None = None) -> None:
        png_b64 = base64.b64encode(make_png()).decode()
        self._manifest = manifest if manifest is not None else _manifest_json()
        self._images = images if images is not None else [{"seed": 1, "content_base64": png_b64}]
        self.posted: list[tuple[str, dict]] = []

    def post_json(self, path: str, payload: dict) -> dict:
        self.posted.append((path, payload))
        return {"manifest": self._manifest, "images": self._images}

    def get_json(self, path: str) -> dict:  # pragma: no cover - unused
        return {}

    def get_bytes(self, path: str) -> bytes:  # pragma: no cover - unused
        return b""


def test_get_backend_constructs_remote() -> None:
    backend = get_backend("remote", base_url="http://svc.example")
    assert isinstance(backend, RemoteBackend)
    assert isinstance(backend, GenBackend)
    assert backend.capabilities().name == "remote"


def test_api_key_becomes_bearer_header() -> None:
    backend = RemoteBackend("https://svc.example", api_key="secret")
    assert backend.transport.headers["Authorization"] == "Bearer secret"


def test_an_api_key_with_an_injected_transport_is_refused_not_dropped() -> None:
    # audit pack-argus-proof-d1cc475534: the key went only to the default transport, so requests left unauthenticated.
    with pytest.raises(ValueError, match="api_key"):
        RemoteBackend("http://svc.example", transport=FakeTransport(), api_key="secret")


@pytest.mark.parametrize("url", ["http://svc.example", "https://svc.example", "ftp://svc.example"])
def test_an_injected_transport_with_an_api_key_is_refused_before_the_url_rules(url: str) -> None:
    # The key never reaches an injected transport, so its URL is not the default transport's to judge.
    with pytest.raises(ValueError, match="api_key is only applied to the default transport"):
        RemoteBackend(url, transport=FakeTransport(), api_key="secret")


def test_api_key_refuses_plaintext_http_for_non_loopback() -> None:
    with pytest.raises(BackendError, match="plaintext HTTP") as exc_info:
        RemoteBackend("http://svc.example", api_key="secret")
    assert "secret" not in str(exc_info.value)


@pytest.mark.parametrize("url", ["http://127.0.0.1:8104", "http://localhost:8104", "http://[::1]:8104"])
def test_api_key_allows_loopback_http(url: str) -> None:
    backend = RemoteBackend(url, api_key="secret")
    assert backend.transport.headers["Authorization"] == "Bearer secret"


def test_api_key_allows_plaintext_http_with_explicit_opt_in() -> None:
    backend = RemoteBackend("http://svc.example", api_key="secret", allow_insecure_http=True)
    assert backend.transport.headers["Authorization"] == "Bearer secret"


def test_api_key_refuses_non_http_scheme_even_with_opt_in() -> None:
    with pytest.raises(BackendError, match="https://"):
        RemoteBackend("ftp://svc.example", api_key="secret", allow_insecure_http=True)


def test_uppercase_https_scheme_allowed_with_api_key() -> None:
    backend = RemoteBackend("HTTPS://svc.example", api_key="secret")
    assert backend.transport.headers["Authorization"] == "Bearer secret"


def test_plaintext_http_without_api_key_still_allowed() -> None:
    backend = RemoteBackend("http://svc.example")
    assert "Authorization" not in backend.transport.headers


@pytest.mark.parametrize("bad_key", ["secret\n", "secret\r\nEvil: 1", "secret\r\n folded", "secret\x00"])
def test_api_key_refuses_control_characters_without_leaking_token(bad_key: str) -> None:
    with pytest.raises(BackendError, match="control characters") as exc_info:
        RemoteBackend("https://svc.example", api_key=bad_key)
    assert "secret" not in str(exc_info.value)


def test_generate_posts_spec_and_trusts_service_manifest(tmp_path: Path) -> None:
    transport = FakeTransport()
    result = RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")
    # the spec was POSTed to /generate
    assert transport.posted[0][0] == "/generate"
    assert transport.posted[0][1]["spec"]["run_id"] == "run-1"
    # the service's manifest is trusted (its engine/hashes), and images saved
    assert result.manifest.engine == "remote-svc" and result.manifest.engine_version == "svc-2.0"
    assert result.images[0].seed == 1 and Path(result.images[0].path).is_file()
    assert (tmp_path / "run" / "manifest.json").is_file()


def test_manifest_run_id_mismatch_raises(tmp_path: Path) -> None:
    transport = FakeTransport(manifest=_manifest_json(run_id="other"))
    with pytest.raises(BackendError, match="run_id"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_invalid_manifest_raises(tmp_path: Path) -> None:
    bad = _manifest_json()
    bad["base_checkpoint"]["sha256"] = "not-a-sha256"  # violates the wire contract
    transport = FakeTransport(manifest=bad)
    with pytest.raises(BackendError, match="invalid manifest"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_incompatible_major_manifest_raises(tmp_path: Path) -> None:
    bad = _manifest_json()
    bad["proof_version"] = "99.0"  # a major this build doesn't understand
    transport = FakeTransport(manifest=bad)
    with pytest.raises(BackendError, match="invalid manifest"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_no_images_raises(tmp_path: Path) -> None:
    transport = FakeTransport(images=[])
    with pytest.raises(BackendError, match="no images"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_image_missing_fields_raises(tmp_path: Path) -> None:
    transport = FakeTransport(images=[{"seed": 1}])  # no content_base64
    with pytest.raises(BackendError, match="content_base64"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_malformed_image_item_raises_backend_error(tmp_path: Path) -> None:
    transport = FakeTransport(images=[None])  # not an object -> BackendError, not raw TypeError
    with pytest.raises(BackendError, match="must be an object"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_manifest_not_matching_spec_raises(tmp_path: Path) -> None:
    bad = _manifest_json()
    bad["prompt"] = "a completely different prompt"  # service substituted the request
    transport = FakeTransport(manifest=bad)
    with pytest.raises(BackendError, match="does not match the requested spec"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_unsafe_image_id_is_rejected(tmp_path: Path) -> None:
    png_b64 = base64.b64encode(make_png()).decode()
    transport = FakeTransport(images=[{"seed": 1, "image_id": "../../evil", "content_base64": png_b64}])
    with pytest.raises(BackendError, match="unsafe image_id"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")


def test_duplicate_seed_images_do_not_overwrite(tmp_path: Path) -> None:
    png_b64 = base64.b64encode(make_png()).decode()
    transport = FakeTransport(
        images=[{"seed": 1, "content_base64": png_b64}, {"seed": 1, "content_base64": png_b64}]  # same seed, no id
    )
    result = RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run")
    paths = {i.path for i in result.images}
    assert len(paths) == 2 and all(Path(p).is_file() for p in paths)  # neither clobbered the other


def test_text_encoders_must_match_the_spec(tmp_path: Path) -> None:
    spec = _spec([1]).model_copy(update={"text_encoders": ["t5.safetensors"]})
    with pytest.raises(BackendError, match="text_encoders"):
        RemoteBackend("http://svc", transport=FakeTransport()).generate(spec, tmp_path / "run")
    ok = _manifest_json()
    ok["text_encoders"] = [{"name": "t5.safetensors", "sha256": "b" * 64}]
    result = RemoteBackend("http://svc", transport=FakeTransport(manifest=ok)).generate(spec, tmp_path / "ok")
    assert result.manifest.text_encoders[0].sha256 == "b" * 64


def _png_b64() -> str:
    return base64.b64encode(make_png()).decode()


@pytest.mark.parametrize("seed", [2, "1", 1.0, True])
def test_an_image_for_an_unrequested_or_non_int_seed_is_refused(tmp_path: Path, seed) -> None:  # noqa: ANN001
    events = []
    transport = FakeTransport(images=[{"seed": seed, "content_base64": _png_b64()}])
    with pytest.raises(BackendError, match="did not request"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1]), tmp_path / "run", events.append)
    assert events[-1].type == "error"


def test_a_requested_seed_without_an_image_is_refused(tmp_path: Path) -> None:
    manifest = _manifest_json()
    manifest["seeds"] = [1, 2]
    transport = FakeTransport(manifest=manifest, images=[{"seed": 1, "content_base64": _png_b64()}])
    with pytest.raises(BackendError, match=r"no image for requested seed\(s\) \[2\]"):
        RemoteBackend("http://svc", transport=transport).generate(_spec([1, 2]), tmp_path / "run")
    assert not (tmp_path / "run" / "manifest.json").exists()
    assert list((tmp_path / "run").glob("*.png")) == []  # seed 1's image was valid, but the run failed: no orphan


def test_a_bad_later_image_leaves_no_earlier_image_on_disk(tmp_path: Path) -> None:
    images = [{"seed": 1, "content_base64": _png_b64()}, {"seed": 99, "content_base64": _png_b64()}]
    events = []
    with pytest.raises(BackendError, match="did not request"):
        RemoteBackend("http://svc", transport=FakeTransport(images=images)).generate(
            _spec([1]), tmp_path / "run", events.append
        )
    assert list((tmp_path / "run").glob("*.png")) == []
    assert [e.type for e in events] == ["start", "error"]  # no "image" event for a file that was never kept


def test_disambiguated_image_ids_never_collide(tmp_path: Path) -> None:
    images = [{"seed": 1, "image_id": i, "content_base64": _png_b64()} for i in ("a", "a-2", "a")]
    result = RemoteBackend("http://svc", transport=FakeTransport(images=images)).generate(_spec([1]), tmp_path / "r")
    ids = [img.image_id for img in result.images]
    assert len(set(ids)) == 3
    assert len({img.path for img in result.images}) == 3


@pytest.mark.parametrize(
    "data", [b"\xff\xd8\xff\xe0" + b"\0" * 32, b"not an image", b"\x89PNG\r\n\x1a\n"], ids=["jpeg", "junk", "truncated"]
)
def test_an_image_that_is_not_a_png_is_refused_not_stored_with_the_requested_size(tmp_path: Path, data: bytes) -> None:
    # audit pack-argus-proof-a2e6039a48: it would be saved as .png, its manifest entry claiming the requested 64x64.
    images = [{"seed": 1, "content_base64": base64.b64encode(data).decode()}]
    with pytest.raises(BackendError, match="not a PNG"):
        RemoteBackend("http://svc", transport=FakeTransport(images=images)).generate(_spec([1]), tmp_path / "run")
    assert list((tmp_path / "run").iterdir()) == []


def test_a_failed_manifest_write_emits_an_error_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argus_proof.backends import base

    def fail(self, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        raise OSError("disk full")

    monkeypatch.setattr(base.Path, "write_text", fail)
    events = []
    with pytest.raises(BackendError, match="disk full"):
        RemoteBackend("http://svc", transport=FakeTransport()).generate(_spec([1]), tmp_path / "run", events.append)
    assert events[-1].type == "error"
    assert list((tmp_path / "run").glob("*.png")) == []
    assert not (tmp_path / "run" / "manifest.json").exists()


def test_a_failed_image_write_removes_the_images_already_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = Path.write_bytes
    written: list[Path] = []

    def flaky(self: Path, data: bytes) -> int:
        if written:
            raise OSError("disk full")
        written.append(self)
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", flaky)
    manifest = _manifest_json()
    manifest["seeds"] = [1, 2]
    images = [{"seed": 1, "content_base64": _png_b64()}, {"seed": 2, "content_base64": _png_b64()}]
    events: list = []
    with pytest.raises(BackendError, match="disk full"):
        RemoteBackend("http://svc", transport=FakeTransport(manifest=manifest, images=images)).generate(
            _spec([1, 2]), tmp_path / "run", events.append
        )
    # The first image really was written before the second failed, so the cleanup had something to remove
    # (audit pack-argus-proof-496dddce26): and it left nothing at all behind, not merely no *.png.
    assert len(written) == 1 and written[0].suffix == ".png"
    assert not written[0].exists()
    assert list((tmp_path / "run").iterdir()) == []
    assert events[-1].type == "error"


def test_any_failure_after_the_writes_removes_the_images_and_the_manifest(tmp_path: Path) -> None:
    # Not a BackendError: a progress sink that raises once the images are on disk still leaves nothing behind.
    events: list = []

    def sink(event) -> None:  # noqa: ANN001
        events.append(event)
        if event.type == "image":
            raise RuntimeError("client went away")

    with pytest.raises(RuntimeError, match="client went away"):
        RemoteBackend("http://svc", transport=FakeTransport()).generate(_spec([1]), tmp_path / "run", sink)
    assert list((tmp_path / "run").glob("*.png")) == []
    assert not (tmp_path / "run" / "manifest.json").exists()
    assert events[-1].type == "error"


def test_a_failed_run_leaves_an_earlier_runs_files_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-run into the same dir that fails must not overwrite, then delete, the earlier run's image and manifest
    (audit pack-argus-proof-4de3caffef): cleanup removes only what this call created."""
    from argus_proof.backends import remote

    out = tmp_path / "run"
    out.mkdir()
    (out / "run-1-1.png").write_bytes(b"earlier image")
    (out / "manifest.json").write_text("earlier manifest")

    def fail(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        raise BackendError("disk full")

    monkeypatch.setattr(remote, "write_manifest", fail)
    with pytest.raises(BackendError, match="disk full"):
        RemoteBackend("http://svc", transport=FakeTransport()).generate(_spec([1]), out)
    assert (out / "run-1-1.png").read_bytes() == b"earlier image"
    assert (out / "manifest.json").read_text() == "earlier manifest"
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "run-1-1.png"]


def test_a_failed_move_restores_destinations_an_earlier_move_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once a move has replaced an earlier run's file, a later move failing must put that file back
    (audit pack-argus-proof-29f21c3afb)."""
    import os

    out = tmp_path / "run"
    out.mkdir()
    (out / "run-1-1.png").write_bytes(b"earlier image")
    (out / "manifest.json").write_text("earlier manifest")
    real = os.replace

    def fail_manifest_publish(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).name == "manifest.json" and ".remote-staging-" in Path(src).parent.name:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(os, "replace", fail_manifest_publish)
    with pytest.raises(BackendError, match="disk full"):
        RemoteBackend("http://svc", transport=FakeTransport()).generate(_spec([1]), out)
    assert (out / "run-1-1.png").read_bytes() == b"earlier image"
    assert (out / "manifest.json").read_text() == "earlier manifest"
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "run-1-1.png"]


def test_a_failed_restore_still_restores_the_rest_and_keeps_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One os.replace failing during rollback must not skip the remaining restores or hide the original error
    (audit pack-argus-proof-a6afc80422). The backup dir is kept and its location logged."""
    import os

    import structlog

    out = tmp_path / "run"
    out.mkdir()
    (out / "run-1-1.png").write_bytes(b"earlier image")
    (out / "manifest.json").write_text("earlier manifest")
    real = os.replace

    def fail_publish_and_manifest_restore(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        src_path, dst_path = Path(src), Path(dst)
        if dst_path.name == "manifest.json" and ".remote-staging-" in src_path.parent.name:
            raise OSError("disk full")
        if ".remote-backup-" in src_path.parent.name and dst_path.name == "manifest.json":
            raise OSError("restore denied")
        real(src, dst)

    monkeypatch.setattr(os, "replace", fail_publish_and_manifest_restore)
    events: list = []
    with (
        structlog.testing.capture_logs() as logs,
        pytest.raises(BackendError, match="disk full") as exc_info,
    ):
        RemoteBackend("http://svc", transport=FakeTransport()).generate(_spec([1]), out, events.append)
    assert isinstance(exc_info.value.__cause__, OSError)
    assert "disk full" in str(exc_info.value.__cause__)
    assert "restore denied" not in str(exc_info.value)
    # The image moved aside before the failed publish is put back; the manifest that could not be restored
    # stays in the backup dir, which is not deleted and is named in the log.
    assert (out / "run-1-1.png").read_bytes() == b"earlier image"
    assert not (out / "manifest.json").exists()
    backups = [p for p in out.iterdir() if p.is_dir() and p.name.startswith(".remote-backup-")]
    assert len(backups) == 1
    assert (backups[0] / "manifest.json").read_text() == "earlier manifest"
    assert sorted(p.name for p in out.iterdir()) == [backups[0].name, "run-1-1.png"]
    assert events[-1].type == "error"
    assert "disk full" in events[-1].message
    assert "restore denied" not in events[-1].message
    assert any(
        entry["event"] == "remote.restore_failed"
        and entry.get("backups") == str(backups[0])
        and Path(str(entry.get("dest"))).name == "manifest.json"
        for entry in logs
    )
