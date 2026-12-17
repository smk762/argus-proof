"""Concrete scorers implementing the :mod:`argus_proof.scoring` protocols.

Each scorer lazy-imports its heavy dependencies (behind the ``[score]`` extra)
and reports ``is_available()`` so the orchestrator skips it cleanly when the
extra isn't installed. Perceptual-hash dedup/diversity land first (lightweight,
CPU-only); identity/quality scorers (the torch stack) follow with #4/#5, and
likeness (DINOv2, for subjects without a human face) with #103, and run-level pose
(argus-puppet over HTTP) and the training-face leak check with #122.
"""

from __future__ import annotations

from argus_proof.scoring.scorers.identity import Embedder, IdentityScorer, InsightFaceEmbedder
from argus_proof.scoring.scorers.leak import LeakScorer
from argus_proof.scoring.scorers.likeness import DEFAULT_LIKENESS_MODEL, Dinov2Embedder, LikenessScorer
from argus_proof.scoring.scorers.phash import PhashDeduper, PhashDiversityScorer
from argus_proof.scoring.scorers.pose import PoseScorer, PuppetClient, PuppetError
from argus_proof.scoring.scorers.quality import (
    ModelScorer,
    ScoreModel,
    clip_score_scorer,
    image_reward_scorer,
    pyiqa_scorer,
)
from argus_proof.scoring.scorers.safety import (
    NudeNetDetector,
    SafetyDetector,
    SafetyScorer,
    safety_tail_aggregate,
)

__all__ = [
    "DEFAULT_LIKENESS_MODEL",
    "Dinov2Embedder",
    "Embedder",
    "IdentityScorer",
    "InsightFaceEmbedder",
    "LeakScorer",
    "LikenessScorer",
    "ModelScorer",
    "NudeNetDetector",
    "PhashDeduper",
    "PhashDiversityScorer",
    "PoseScorer",
    "PuppetClient",
    "PuppetError",
    "SafetyDetector",
    "SafetyScorer",
    "ScoreModel",
    "clip_score_scorer",
    "image_reward_scorer",
    "pyiqa_scorer",
    "safety_tail_aggregate",
]
