"""Fail unless every scorer the ``[score]`` extra provides can run in this environment.

A pin that resolves but doesn't import (pyiqa 0.1.12 on numpy 2, #98) doesn't
crash anything: the scorer reports ``is_available() == False`` and its metric
silently drops out of every report. CI's score-imports job and the ``-score``
image build (#99) run this so that becomes a failure instead.

The heavy packages are imported directly first, so a failure prints the real
traceback rather than only ``available: False``. Safety and pose are not checked:
they need a NudeNet service (``PROOF_NUDENET_URL``) and an argus-puppet service
(``PROOF_PUPPET_URL``), not a package.
"""

from __future__ import annotations

import contextlib
import glob
import importlib
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys

PACKAGES = ("torch", "transformers", "pyiqa", "insightface", "onnxruntime", "PIL", "imagehash")
NEEDS_A_SERVICE = {"safety", "pose"}
# Libraries the host provides, never a package: the CUDA driver.
HOST_LIBS = {"libcuda.so.1"}
# ldd maps one local library. Longer than this is a stuck child, not work.
LDD_TIMEOUT_S = 30


def missing_cuda_libs() -> list[str]:
    """The shared libraries onnxruntime-gpu's CUDA provider links that no installed nvidia-* package provides.

    Without them the provider fails to load and InsightFace (identity) silently runs on CPU (#109). Read with ``ldd``
    against every ``site-packages/nvidia/*/lib`` directory (where ``onnxruntime.preload_dlls()`` looks), so it needs
    no GPU and runs in the image build's smoke test. Empty when onnxruntime-gpu isn't installed (CI's CPU job).
    ``ldd`` is killed if it exceeds ``LDD_TIMEOUT_S``, then waited on again with that same timeout: a child that
    hangs, or survives the kill, fails the check instead of holding the build forever. A non-zero ``ldd`` exit
    also fails the check: its empty map would otherwise report every CUDA library as present.
    """
    try:
        importlib.metadata.distribution("onnxruntime-gpu")
    except importlib.metadata.PackageNotFoundError:
        return []
    import onnxruntime

    capi = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
    provider = os.path.join(capi, "libonnxruntime_providers_cuda.so")
    ldd = shutil.which("ldd")
    if not os.path.isfile(provider) or ldd is None:
        return [f"can't check: {'no ldd' if ldd is None else 'no ' + provider}"]
    roots = {os.path.dirname(os.path.dirname(onnxruntime.__file__))}
    dirs = sorted(
        {os.path.dirname(p) for root in roots for p in glob.glob(f"{root}/nvidia/**/lib*.so*", recursive=True)}
    )
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([*dirs, capi])}
    # subprocess.run(timeout=) kills on expiry, then wait()s with no timeout, so a child that survives the kill
    # still hangs this check. Wait again with a timeout, and don't parse a partial map (that would false-pass).
    proc = subprocess.Popen(  # noqa: S603 - ldd comes from PATH; provider is the local CUDA library
        [ldd, provider],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        out, err = proc.communicate(timeout=LDD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=LDD_TIMEOUT_S)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
        return ["can't check: ldd timed out"]
    if proc.returncode != 0:
        # ldd exited non-zero with little or no stdout (wrong architecture, corrupt .so, ldd itself erroring): parse
        # nothing, since an empty map would report every CUDA library as present.
        return [f"can't check: ldd failed (rc={proc.returncode}, stderr={err.strip()})"]
    return [m for m in re.findall(r"^\s*(\S+) => not found", out, re.MULTILINE) if m not in HOST_LIBS]


def clip_embeds_are_tensors() -> bool:
    """Whether ``CLIPModel``'s forward still returns ``image_embeds`` and ``text_embeds`` tensors, which proof's CLIP
    score reads. transformers 5 changed ``get_image_features`` to an output object, which crashed torchmetrics'
    CLIPScore and the whole scoring pass (#109); this catches the next such change. A tiny random model: nothing
    downloaded."""
    import torch
    from transformers import CLIPConfig, CLIPModel

    small = {"hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2, "num_hidden_layers": 1}
    config = CLIPConfig(
        text_config={**small, "vocab_size": 64, "max_position_embeddings": 16},
        vision_config={**small, "image_size": 32, "patch_size": 16},
        projection_dim=8,
    )
    with torch.no_grad():
        out = CLIPModel(config).eval()(
            input_ids=torch.ones(1, 4, dtype=torch.long), pixel_values=torch.zeros(1, 3, 32, 32)
        )
    image, text = getattr(out, "image_embeds", None), getattr(out, "text_embeds", None)
    return isinstance(image, torch.Tensor) and isinstance(text, torch.Tensor) and image.shape == text.shape == (1, 8)


def main() -> int:
    for name in PACKAGES:
        # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import - names from the PACKAGES constant only
        module = importlib.import_module(name)  # raises with the real traceback
        print(f"import {name} {getattr(module, '__version__', '')}".rstrip())

    from argus_proof.evaluate import all_reporting_scorers

    missing = []
    for scorer in all_reporting_scorers():
        prov = scorer.provenance()
        if prov.metric in NEEDS_A_SERVICE:
            continue
        ok = scorer.is_available()
        print(f"scorer {prov.metric} ({prov.name}): {'available' if ok else 'UNAVAILABLE'}")
        if not ok:
            missing.append(prov.metric)
    failed = False
    if missing:
        print(f"unavailable scorers: {', '.join(missing)}", file=sys.stderr)
        failed = True
    if not clip_embeds_are_tensors():
        print("clip_score: transformers' CLIPModel returns no image_embeds/text_embeds tensors", file=sys.stderr)
        failed = True
    if libs := missing_cuda_libs():
        print(f"onnxruntime-gpu: the CUDA provider can't load, missing {', '.join(libs)}", file=sys.stderr)
        failed = True
    else:
        print("onnxruntime-gpu: CUDA provider libraries resolve (or onnxruntime-gpu isn't installed)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
