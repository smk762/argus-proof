"""Shared helpers for the concrete scorers.

Kept in one place so the import-availability probe, the ``[0, 1]`` clamp, and the
perceptual-hash cache are consistent across every scorer instead of copy-pasted.
"""

from __future__ import annotations

import gc
import importlib
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from argus_cortex.settings import Setting
    from imagehash import ImageHash

    from argus_proof.models import ModelRef


def module_available(*names: str) -> bool:
    """Whether every named module imports cleanly.

    Catches *any* import-time failure, not just :class:`ImportError` — a
    half-installed torch/onnxruntime/insightface stack raises ``OSError`` /
    ``RuntimeError`` (missing libGL, CUDA/driver mismatch, numpy ABI break), and
    a scorer's ``is_available()`` must report ``False`` for those rather than let
    the exception crash the whole scoring run.
    """
    for name in names:
        try:
            importlib.import_module(name)
        except Exception:
            return False
    return True


def scorer_url(base_url: str | None, peer: str, setting: Setting) -> str:
    """The service a scorer calls: *base_url* when given, else *setting*, else *peer*'s suite-wide URL, else ``""``.

    A URL that is set but malformed raises :class:`~argus_cortex.peers.PeerRefused`: a typo must not read as "not
    configured".
    """
    from urllib.parse import urlsplit

    from argus_cortex.peers import PeerRefused, peer_url

    if base_url is not None:
        url = base_url.strip()
        parsed = urlsplit(url)
        if not url or parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise PeerRefused(f"base_url for {peer} is not a valid http(s) URL: {base_url!r}")
        return url
    return peer_url(peer, setting.name, *setting.aliases) or ""


def pin_file(name: str, path: Path) -> ModelRef:
    """*path* pinned by SHA256 under *name* (hashed once per process, see :func:`argus_cortex.hashing.sha256_cached`)."""
    from argus_cortex.hashing import sha256_cached

    from argus_proof.models import ModelRef

    return ModelRef(name=name, sha256=sha256_cached(path))


def hf_cached_file(model: str, filenames: Iterable[str], revision: str | None = None) -> Path | None:
    """The first of *filenames* that *model* has on this host, or ``None``.

    *model* is a local ``save_pretrained`` directory or a Hugging Face Hub id; a
    Hub id is looked up in the local cache only, never downloaded. List the
    filenames in the order ``transformers`` prefers them (safetensors first).
    """
    local = Path(model).expanduser()
    if local.is_dir():
        return next((local / f for f in filenames if (local / f).is_file()), None)
    if not module_available("huggingface_hub"):
        return None
    from huggingface_hub import try_to_load_from_cache

    try:
        from huggingface_hub.errors import HFValidationError
    except ImportError:  # huggingface_hub < 0.25 kept it in utils
        from huggingface_hub.utils import HFValidationError

    for filename in filenames:
        try:
            cached = try_to_load_from_cache(model, filename, revision=revision)
        except HFValidationError:
            # A missing directory, a relative path, or anything else that is not a
            # Hub repo id. Callers treat None as "not on this host".
            return None
        if isinstance(cached, str):
            return Path(cached)
    return None


def weight_pins(model: object) -> tuple[ModelRef | None, list[ModelRef]]:
    """``(model_file, extra_files)`` for a scorer's provenance, from *model*'s ``weight_refs()``.

    A model that has no ``weight_refs``, or hasn't loaded yet, pins nothing; one
    that loaded but couldn't find its files logs that itself.
    """
    weight_refs = getattr(model, "weight_refs", None)
    if not callable(weight_refs):
        return None, []
    refs = list(weight_refs())
    if not refs:
        return None, []
    return refs[0], refs[1:]


def release_models(scorers: Iterable[object]) -> None:
    """Free every model *scorers* loaded, then hand the GPU memory back.

    Calls each scorer's ``unload()`` (where it has one), collects the dropped
    objects, and empties torch's CUDA cache when torch is already imported (it
    is never imported here). Scoring calls this before its GPU lease ends, so
    proof keeps no model resident between leases (``gpu-tenant.yaml``).
    """
    for scorer in scorers:
        unload = getattr(scorer, "unload", None)
        if callable(unload):
            unload()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile *q* in ``[0, 1]`` of an ascending list.

    Shared by the tail-aggregate views (safety, policy moderation) that care about
    the extremes of a distribution rather than its mean. Empty list → ``0.0``.
    """
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    if lo + 1 >= len(sorted_values):
        return sorted_values[-1]
    return sorted_values[lo] + (pos - lo) * (sorted_values[lo + 1] - sorted_values[lo])


def evenly(items: Sequence, limit: int) -> list:
    """At most *limit* of *items*, evenly spaced (deterministic): how a large training export is sampled."""
    if len(items) <= limit:
        return list(items)
    return [items[(i * len(items)) // limit] for i in range(limit)]


def export_label(path: Path, export_dir: Path | None) -> str:
    """A training image as a report names it: relative to the export, else its file name (never a host path)."""
    if export_dir is not None:
        try:
            return path.resolve().relative_to(export_dir.resolve()).as_posix()
        except ValueError:
            pass
    return path.name


# Process-lifetime pHash cache, keyed by (path, size, mtime, hash_size) so an
# edited file re-hashes. Shared across the deduper and diversity scorer (and
# repeated runs) so each image is opened and hashed once, not once per scorer.
_phash_cache: dict[tuple[str, int, int, int], ImageHash] = {}


def phash_of(path: str, hash_size: int) -> ImageHash:
    """Perceptual hash of *path*, memoized by ``(path, size, mtime, hash_size)``."""
    import imagehash
    from PIL import Image

    resolved = Path(path)
    st = resolved.stat()
    key = (str(resolved), st.st_size, st.st_mtime_ns, hash_size)
    cached = _phash_cache.get(key)
    if cached is None:
        with Image.open(resolved) as im:
            cached = imagehash.phash(im, hash_size=hash_size)
        _phash_cache[key] = cached
    return cached
