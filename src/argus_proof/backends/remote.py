"""Remote / cloud generation backend — offload generation to a hosted service.

Posts a :class:`~argus_proof.models.RunSpec` to an HTTP endpoint that speaks the
proof wire and returns a :class:`~argus_proof.models.RunManifest` plus the images
it produced (base64-encoded). This is the "hosted SDXL+LoRA endpoint" backend: it
runs generation on someone else's GPU (a self-hosted proof-gen service, or a thin
wrapper in front of Replicate / fal / another provider), selectable by config like
any other backend.

Unlike the local backends, the weights aren't on this machine, so the manifest is
**built by the service** (which hashes the weights it actually used) and validated
here as a :class:`RunManifest` — proof's contract (SHA256-pinned models,
``proof_version``) is enforced at the boundary; the service is trusted for the
hashes it reports. Credentials are an ``Authorization: Bearer`` header via
``api_key``. The HTTP layer is the shared injectable
:class:`~argus_proof.backends.http.Transport`, so this is unit-testable offline.
"""

from __future__ import annotations

import contextlib
import ipaddress
import os
import shutil
import tempfile
import urllib.parse
from pathlib import Path

import structlog
from pydantic import ValidationError

from argus_proof.backends.base import (
    MANIFEST_NAME,
    BackendError,
    GenResult,
    ProgressSink,
    safe_image_id,
    write_manifest,
)
from argus_proof.backends.http import Transport, UrllibTransport, decode_base64_image
from argus_proof.backends.pnginfo import read_dimensions
from argus_proof.models import BackendCapabilities, GeneratedImage, ProgressEvent, ProofError, RunManifest, RunSpec

logger = structlog.get_logger()

BACKEND_NAME = "remote"


def _is_loopback_host(hostname: str | None) -> bool:
    """Return whether *hostname* refers to a local loopback interface."""
    if not hostname:
        return False
    host = hostname.lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class RemoteBackend:
    """Generate via a hosted endpoint that speaks the proof wire.

    ``base_url`` is the service root; ``api_key`` (if given) is sent as a bearer
    token and requires ``https://`` unless the target is loopback or
    ``allow_insecure_http=True``. ``transport`` defaults to :class:`UrllibTransport`
    and is injectable for testing; an injected transport carries its own headers, so
    passing ``api_key`` with it is refused rather than dropped. The endpoint must accept
    ``POST /generate`` with ``{"spec": <RunSpec>}`` and return ``{"manifest": <RunManifest>,
    "images": [{"seed", "image_id"?, "content_base64"}]}``.
    """

    def __init__(
        self,
        base_url: str,
        transport: Transport | None = None,
        api_key: str | None = None,
        timeout: float = 600.0,
        *,
        allow_insecure_http: bool = False,
    ) -> None:
        if transport is not None and api_key:
            # The key would be dropped and every request go out unauthenticated, surfacing only as remote 401s.
            raise ValueError(
                "RemoteBackend: api_key is only applied to the default transport; set it on the injected one"
            )
        if api_key:
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in api_key):
                raise BackendError("remote backend api_key must not contain control characters")
            parts = urllib.parse.urlsplit(base_url)
            scheme = parts.scheme.lower()
            if scheme != "https":
                if scheme == "http" and (allow_insecure_http or _is_loopback_host(parts.hostname)):
                    pass
                elif scheme == "http":
                    raise BackendError(
                        f"remote backend refuses to send api_key over plaintext HTTP to {base_url!r}; "
                        "use https://, or pass allow_insecure_http=True / set ARGUS_PROOF_REMOTE_ALLOW_HTTP=1 "
                        "for a trusted LAN"
                    )
                else:
                    raise BackendError(
                        f"remote backend requires an https:// base_url when api_key is set, not {base_url!r}"
                    )
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.transport = transport or UrllibTransport(base_url, timeout=timeout, headers=headers, label="remote")

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name=BACKEND_NAME,
            supports_seed_set=True,
            max_loras=None,
            reads_pnginfo=False,
            streams_progress=False,
        )

    def generate(self, spec: RunSpec, out_dir: Path, progress: ProgressSink | None = None) -> GenResult:
        """Run *spec* on the remote service, writing the returned images under *out_dir*."""
        logger.debug("remote.generate", run_id=spec.run_id, seeds=len(spec.seeds), out_dir=str(out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)

        def emit(event: ProgressEvent) -> None:
            if progress is not None:
                progress(event)

        total = len(spec.seeds)
        emit(ProgressEvent(run_id=spec.run_id, type="start", total=total))

        created: list[Path] = []
        replaced: list[tuple[Path, Path]] = []
        staging: Path | None = None
        backups: Path | None = None
        try:
            resp = self.transport.post_json("/generate", {"spec": spec.model_dump(mode="json")})
            manifest = self._parse_manifest(resp, spec)
            decoded = self._collect_images(resp, spec, out_dir)
            images = [img for img, _ in decoded]
            if not images:
                raise BackendError(f"remote service returned no images for run {spec.run_id!r}")
            missing = sorted(set(spec.seeds) - {img.seed for img in images})
            if missing:
                # The manifest claims these seeds; with no image for them it would misdescribe the run.
                raise BackendError(f"remote service returned no image for requested seed(s) {missing}")
            # Only a fully validated response touches out_dir, and only once every file is written: the images and
            # the manifest go to a staging dir first, then move into place. An existing destination is moved aside
            # first and put back if a later move fails, so an earlier run's file is neither left overwritten nor
            # deleted; cleanup removes only the files this call created.
            staging = Path(tempfile.mkdtemp(prefix=".remote-staging-", dir=out_dir))
            moves: list[tuple[Path, Path]] = []
            for img, data in decoded:
                path = Path(img.path)
                try:
                    (staging / path.name).write_bytes(data)
                except OSError as exc:
                    raise BackendError(f"could not write remote image {img.image_id!r}: {exc}") from exc
                moves.append((staging / path.name, path))
            write_manifest(staging, manifest)
            moves.append((staging / MANIFEST_NAME, out_dir / MANIFEST_NAME))
            for src, dest in moves:
                existed = dest.exists()
                try:
                    if existed:
                        if backups is None:
                            backups = Path(tempfile.mkdtemp(prefix=".remote-backup-", dir=out_dir))
                        held = backups / dest.name
                        os.replace(dest, held)
                        replaced.append((held, dest))
                    os.replace(src, dest)
                except OSError as exc:
                    raise BackendError(f"could not move {dest.name} into {out_dir}: {exc}") from exc
                if not existed:
                    created.append(dest)
            for img in images:
                emit(ProgressEvent(run_id=spec.run_id, type="image", seed=img.seed, image_id=img.image_id))
            replaced.clear()
        except Exception as exc:
            # Any failure, not only a BackendError (a progress sink that raises mid-run, say): a failed run leaves
            # no orphan image and no manifest of its own, and the original error propagates. Destinations this call
            # already replaced go back to the bytes moved aside before the replace. One restore failing (the same
            # filesystem fault, say) must not skip the rest, replace this error (callers record a failed run only
            # for BackendError), or delete the backup dir that still holds what could not be put back.
            for path in created:
                path.unlink(missing_ok=True)
            restore_failed = False
            for held, dest in reversed(replaced):
                try:
                    os.replace(held, dest)
                except OSError as restore_exc:
                    restore_failed = True
                    backup_dir = backups if backups is not None else held.parent
                    logger.warning(
                        "remote.restore_failed",
                        run_id=spec.run_id,
                        dest=str(dest),
                        backups=str(backup_dir),
                        error=str(restore_exc),
                    )
            if not restore_failed:
                replaced.clear()
            with contextlib.suppress(Exception):
                emit(ProgressEvent(run_id=spec.run_id, type="error", message=str(exc)))
            raise
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            if backups is not None and not replaced:
                shutil.rmtree(backups, ignore_errors=True)

        emit(ProgressEvent(run_id=spec.run_id, type="done", completed=total, total=total))
        return GenResult(manifest=manifest, images=images)

    def _parse_manifest(self, resp: dict, spec: RunSpec) -> RunManifest:
        raw = resp.get("manifest")
        if not isinstance(raw, dict):
            raise BackendError(f"remote service returned no manifest for run {spec.run_id!r}")
        try:
            manifest = RunManifest.model_validate(raw)  # enforces proof_version + SHA256-pinned models
        except (ValidationError, ProofError) as exc:
            raise BackendError(f"remote service returned an invalid manifest: {exc}") from exc
        if manifest.run_id != spec.run_id:
            raise BackendError(f"remote manifest run_id {manifest.run_id!r} != requested {spec.run_id!r}")
        self._check_matches_spec(manifest, spec)
        return manifest

    @staticmethod
    def _check_matches_spec(manifest: RunManifest, spec: RunSpec) -> None:
        """The service is trusted for the model *hashes* it reports, not for
        silently substituting the request — the recorded manifest must describe the
        run that was asked for, or reproducibility is a fiction."""
        manifest_vae = manifest.vae.name if manifest.vae else None
        mismatches = [
            field
            for field, want, got in (
                ("base_checkpoint", spec.base_checkpoint, manifest.base_checkpoint.name),
                ("vae", spec.vae, manifest_vae),
                ("text_encoders", list(spec.text_encoders), [te.name for te in manifest.text_encoders]),
                ("prompt", spec.prompt, manifest.prompt),
                ("negative_prompt", spec.negative_prompt, manifest.negative_prompt),
                ("sampling", spec.sampling, manifest.sampling),
                ("seeds", list(spec.seeds), list(manifest.seeds)),
                (
                    "loras",
                    [(lo.name, lo.weight) for lo in spec.loras],
                    [(lo.name, lo.weight) for lo in manifest.loras],
                ),
            )
            if want != got
        ]
        if mismatches:
            raise BackendError(f"remote manifest does not match the requested spec: {mismatches}")

    def _collect_images(self, resp: dict, spec: RunSpec, out_dir: Path) -> list[tuple[GeneratedImage, bytes]]:
        """Decode and validate every returned image → ``(image, bytes)`` pairs. Writes nothing: the caller does,
        once the whole response has passed."""
        produced: list[tuple[GeneratedImage, bytes]] = []
        seen: set[str] = set()
        requested = set(spec.seeds)
        for index, item in enumerate(resp.get("images") or []):
            if not isinstance(item, dict) or "seed" not in item or "content_base64" not in item:
                raise BackendError(f"remote image {index} must be an object with 'seed' and 'content_base64'")
            seed = item["seed"]
            # bool is an int subclass; neither it nor a float/str is a seed.
            if type(seed) is not int or seed not in requested:
                raise BackendError(f"remote image {index} has seed {seed!r}, which the run did not request")
            data = decode_base64_image(item["content_base64"], context=f"remote image {index}")
            # Validate a service-supplied image_id before it becomes a filename
            # (a hostile/buggy endpoint must not dictate a write path); disambiguate
            # a collision (e.g. two images for one seed) so neither overwrites —
            # including a collision with an earlier disambiguated id.
            base_id = safe_image_id(str(item.get("image_id") or f"{spec.run_id}-{seed}"))
            image_id, n = base_id, index
            while image_id in seen:
                image_id = f"{base_id}-{n}"
                n += 1
            seen.add(image_id)

            path = out_dir / f"{image_id}.png"
            # It is saved as .png and its manifest entry records the size it really has, so it must be a PNG with a
            # readable size: never the requested size standing in for a JPEG or a corrupt reply.
            dims = read_dimensions(data)
            if dims is None:
                raise BackendError(f"remote image {index} (seed {seed}) is not a PNG")
            image = GeneratedImage(
                image_id=image_id, run_id=spec.run_id, seed=seed, path=str(path), width=dims[0], height=dims[1]
            )
            produced.append((image, data))
        return produced
