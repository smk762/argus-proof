"""Training-face leak: does an output reproduce one real person from the training set? (#122)

A ``concept`` LoRA trained on many different people (a "basketball player in action" look) can memorise one of
them and render that person instead of the type. Identity scoring can't see it: ArcFace ``identity`` wants a
*high* match to *held-out* references of one person (ADR 0003). This check is the opposite: it embeds every face
in the run's **training export** with the same ArcFace stack, groups the faces into identities, and reports how
close each output face comes to its nearest training face. Lower is better.

* Aggregated by the **max**, never the mean: one output that is one real person is the failure, however low the
  average. :class:`~argus_proof.models.LeakReport` keeps every output's nearest match, closest first, so a gate
  threshold chosen later can count how many outputs cross it.
* Each match names the training identity it fell in and how many training images that identity has, so a leak
  traces back to an over-represented person (curator's identity balance predicts it).
* Runs for any target category: the primary face check for ``concept``, and for ``identity`` it catches exact
  training frames the pHash dedup only partly covers.

Only the largest face of each image is embedded, on both sides (the :class:`~argus_proof.scoring.scorers.identity.
Embedder` contract); a background person in a training image is not compared. The training set is sampled evenly
to at most :data:`MAX_TRAINING_IMAGES` and its embeddings are cached for the process. The identity grouping is
leader clustering at :data:`DEFAULT_CLUSTER_THRESHOLD` over the training images in sorted order (deterministic);
the threshold is a placeholder, not calibrated on a real run.

What wasn't measured is ``None``, never ``0.0``: no readable training export, no face in the training set, or no
face in any output each leave the block's numbers empty and say why.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from argus_proof.models import LeakCluster, LeakMatch, LeakReport, ScorerProvenance
from argus_proof.scoring.scorers._util import evenly, export_label, module_available, weight_pins
from argus_proof.scoring.scorers.identity import Embedder, InsightFaceEmbedder, _ref_key

if TYPE_CHECKING:
    import numpy as np

    from argus_proof.models import GeneratedImage

logger = structlog.get_logger()

# ArcFace cosine at or above which two training faces are read as one person. buffalo_l puts photos of one person
# around 0.4 and above and unrelated people under 0.3; a placeholder until a real run calibrates it.
DEFAULT_CLUSTER_THRESHOLD = 0.4
# Training images embedded per run, sampled evenly over the sorted export (one face each).
MAX_TRAINING_IMAGES = 1000
# Training embeddings kept for the process (one entry per image and embedder; a vector is ~2 KiB). Cleared whole
# when full: a later run re-embeds rather than growing without bound.
MAX_CACHED_EMBEDDINGS = 50_000

_training_cache: dict[tuple[str, tuple[str, int, int]], tuple[bool, np.ndarray | None]] = {}


def _unit(vec: Sequence[float] | None) -> np.ndarray | None:
    """*vec* as a unit float32 vector; ``None`` for no face, a zero vector or a non-finite one."""
    import numpy as np

    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm == 0.0:
        return None
    return arr / norm


def cluster_identities(vectors: np.ndarray, threshold: float) -> list[int]:
    """Group unit *vectors* (rows) into identities: each joins the most similar existing cluster centroid when that
    cosine is at least *threshold*, else starts a new cluster. Deterministic for a given row order."""
    import numpy as np

    labels: list[int] = []
    sums = np.zeros_like(vectors)
    centroids = np.zeros_like(vectors)
    k = 0
    for row in vectors:
        if k:
            sims = centroids[:k] @ row
            best = int(np.argmax(sims))
            if float(sims[best]) >= threshold:
                labels.append(best)
                sums[best] += row
                centroids[best] = sums[best] / (np.linalg.norm(sums[best]) or 1.0)
                continue
        sums[k] = row
        centroids[k] = row
        labels.append(k)
        k += 1
    return labels


class LeakScorer:
    """Run-level training-face leak (see the module docstring) → :class:`~argus_proof.models.LeakReport`.

    *embedder* defaults to InsightFace ``buffalo_l``, the stack identity scoring uses, so it runs inside the
    scoring pass's GPU lease and frees its model before the lease ends.
    """

    metric = "leak"
    name = "leak"
    uses_gpu = True  # InsightFace on onnxruntime-gpu in the -score image

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        cluster_threshold: float = DEFAULT_CLUSTER_THRESHOLD,
        max_training_images: int = MAX_TRAINING_IMAGES,
    ) -> None:
        self._embedder = embedder
        self.cluster_threshold = cluster_threshold
        self.max_training_images = max_training_images

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = InsightFaceEmbedder()
        return self._embedder

    def unload(self) -> None:
        """Drop the embedder's model (see :func:`~argus_proof.scoring.scorers._util.release_models`)."""
        unload = getattr(self._embedder, "unload", None)
        if callable(unload):
            unload()

    def is_available(self) -> bool:
        return module_available("numpy") and self.embedder.is_available()

    def provenance(self) -> ScorerProvenance:
        model_file, extra_files = weight_pins(self.embedder)
        return ScorerProvenance(
            name=self.name,
            metric=self.metric,
            model=self.embedder.name,
            model_file=model_file,
            extra_files=extra_files,
        )

    def _training_vector(self, path: Path) -> tuple[bool, np.ndarray | None]:
        """Whether *path* has a face, and its unit vector (``None`` for a face whose embedding is degenerate)."""
        key = (self.embedder.name, _ref_key(path))
        if key not in _training_cache:
            if len(_training_cache) >= MAX_CACHED_EMBEDDINGS:
                _training_cache.clear()
            raw = self.embedder.embed(path)
            _training_cache[key] = (raw is not None, _unit(raw))
        return _training_cache[key]

    def score(
        self,
        images: Sequence[GeneratedImage],
        *,
        training: Sequence[Path] | None,
        export_dir: Path | None = None,
        training_note: str | None = None,
    ) -> LeakReport:
        """Match each output's face to the training set's faces → a :class:`LeakReport`.

        *training* is the run's training images when the export is readable here (*export_dir* names them in the
        report); ``None`` with *training_note* saying why not. A training image that can't be read is skipped and
        counted in ``not_checked``; an output that can't be read raises, as every per-image scorer does.
        """
        import numpy as np
        from argus_cortex.hashing import sha256_cached

        report = LeakReport(
            count=len(images),
            model=self.embedder.name,
            cluster_threshold=self.cluster_threshold,
            training=training_note,
        )
        if training is None:
            report.not_checked.append(f"leak: {training_note or 'not checked: no training export'}")
            return report

        sampled = evenly(sorted(training), self.max_training_images)
        report.training_images = len(sampled)
        sampled_note = f" (sampled evenly from {len(training)})" if len(sampled) < len(training) else ""
        report.training = f"compared: {len(sampled)} training images{sampled_note}"
        faces: list[Path] = []
        vectors: list[np.ndarray] = []
        unreadable = 0
        degenerate_training = 0
        for path in sampled:
            try:
                has_face, vec = self._training_vector(path)
            except (OSError, ValueError) as exc:  # PIL's UnidentifiedImageError is an OSError
                unreadable += 1
                logger.warning("leak.training_unreadable", image=path.name, error=str(exc))
                continue
            if vec is not None:
                faces.append(path)
                vectors.append(vec)
            elif has_face:
                degenerate_training += 1
        if unreadable:
            report.not_checked.append(f"leak: {unreadable} training image(s) could not be read")
        if degenerate_training:
            report.not_checked.append(f"leak: {degenerate_training} training face(s) had a degenerate embedding")
        report.training_faces = len(faces)
        if not faces:
            report.not_checked.append(
                "leak: no usable face in the training images"
                if degenerate_training
                else "leak: no face found in the training images"
            )
            return report

        train = np.stack(vectors)
        labels = cluster_identities(train, self.cluster_threshold)
        sizes: dict[int, int] = {}
        first: dict[int, Path] = {}
        for label, path in zip(labels, faces, strict=True):
            sizes[label] = sizes.get(label, 0) + 1
            first.setdefault(label, path)
        report.training_clusters = len(sizes)
        report.largest_cluster_share = max(sizes.values()) / len(faces)

        matches: list[LeakMatch] = []
        no_face = 0
        degenerate = 0
        for img in images:
            raw = self.embedder.embed(Path(img.path))
            vec = _unit(raw)
            if vec is None:
                # No face and a face whose embedding is zero or not finite are different: both are left out of the
                # comparison, and both have to show up in not_checked (audit pack-argus-proof-f4fb3bffe8).
                if raw is None:
                    no_face += 1
                else:
                    degenerate += 1
                continue
            sims = train @ vec
            nearest = int(np.argmax(sims))
            label = labels[nearest]
            matches.append(
                LeakMatch(
                    image_id=img.image_id,
                    similarity=float(np.clip(sims[nearest], -1.0, 1.0)),
                    training_image=export_label(faces[nearest], export_dir),
                    training_sha256=sha256_cached(faces[nearest]),
                    cluster=label,
                    cluster_size=sizes[label],
                )
            )
        if no_face:
            report.not_checked.append(f"leak: {no_face} output(s) had no detectable face and were not compared")
        if degenerate:
            report.not_checked.append(f"leak: {degenerate} output face(s) had a degenerate embedding")
        matches.sort(key=lambda m: m.similarity, reverse=True)
        report.faces = len(matches)
        report.matches = matches
        if not matches:
            report.not_checked.append(
                "leak: no usable face in the outputs" if degenerate else "leak: no face found in the outputs"
            )
            return report
        report.max_similarity = matches[0].similarity
        report.median_similarity = statistics.median(m.similarity for m in matches)
        by_cluster: dict[int, list[LeakMatch]] = {}
        for m in matches:
            by_cluster.setdefault(m.cluster, []).append(m)
        report.clusters = [
            LeakCluster(
                cluster=label,
                size=sizes[label],
                example=export_label(first[label], export_dir),
                n_matched=len(ms),
                max_similarity=ms[0].similarity,
            )
            for label, ms in sorted(by_cluster.items(), key=lambda kv: -kv[1][0].similarity)
        ]
        return report


__all__ = ["DEFAULT_CLUSTER_THRESHOLD", "MAX_TRAINING_IMAGES", "LeakScorer", "cluster_identities"]
