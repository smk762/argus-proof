"""The training-face leak check (#122): scorer, pipeline, gate, recommend and CLI."""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import pytest
from argus_cortex.hashing import sha256_cached
from fakebackend import FakeBackend, save_png
from test_scorers_identity import FakeEmbedder
from typer.testing import CliRunner

import argus_proof.evaluate as evaluate
from argus_proof.acceptance import FACE_LEAK, evaluate_acceptance
from argus_proof.cli import app
from argus_proof.models import (
    AcceptanceThresholds,
    AggregateScores,
    EvalReport,
    GeneratedImage,
    LeakMatch,
    LeakReport,
    LoRASpec,
    ModelRef,
    RunSpec,
    SamplingParams,
    Verdict,
)
from argus_proof.recommend import RecommendConfig, recommend
from argus_proof.scoring.scorers import LeakScorer
from argus_proof.scoring.scorers import leak as leak_mod
from argus_proof.scoring.scorers.leak import cluster_identities

SAMPLING = SamplingParams(sampler="euler", scheduler="normal", steps=8, cfg=5.0, width=16, height=16)
runner = CliRunner()

# Three training people as orthogonal unit vectors, a direction nobody in training has, and two tilt axes: training
# variations of a person tilt along one, outputs along the other, so an output's cosine to a person is exactly the
# one it was built with.
ANA, BEN, CAL, NOBODY, _TRAIN_TILT, _OUTPUT_TILT = ([1.0 if i == j else 0.0 for i in range(6)] for j in range(6))


def near(vec: list[float], cos: float, *, output: bool = False) -> list[float]:
    """A unit vector at cosine *cos* to the unit vector *vec*."""
    other = math.sqrt(1.0 - cos * cos)
    tilt = _OUTPUT_TILT if output else _TRAIN_TILT
    return [cos * v + other * t for v, t in zip(vec, tilt, strict=True)]


@pytest.fixture(autouse=True)
def _empty_cache() -> None:
    leak_mod._training_cache.clear()


def _export(tmp_path: Path, people: dict[str, list[float] | None]) -> tuple[Path, list[Path]]:
    """A curator export whose training images are named by *people*'s keys (each a distinct PNG)."""
    export = tmp_path / "export"
    export.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, name in enumerate(people):
        path = export / "train" / f"{name}.png"
        save_png(path, color=(i * 7 % 256, 40, 40))
        paths.append(path)
    (export / "manifest.jsonl").write_text("", encoding="utf-8")
    return export, paths


def _outputs(tmp_path: Path, names: list[str]) -> list[GeneratedImage]:
    out = []
    for i, name in enumerate(names, start=1):
        path = tmp_path / "run" / f"{name}.png"
        save_png(path, color=(200, i * 9 % 256, 10))
        out.append(GeneratedImage(image_id=name, run_id="run-1", seed=i, path=str(path), width=16, height=16))
    return out


TRAINING = {"ana-1": ANA, "ana-2": near(ANA, 0.9), "ana-3": near(ANA, 0.85), "ben-1": BEN, "cal-1": CAL}


# --------------------------------------------------------------------------
# the scorer
# --------------------------------------------------------------------------


def test_each_output_face_is_matched_to_its_nearest_training_identity(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, TRAINING)
    outputs = _outputs(tmp_path, ["out-ana", "out-ben", "out-generic", "out-noface"])
    vectors = {
        **TRAINING,
        "out-ana": near(ANA, 0.8, output=True),
        "out-ben": near(BEN, 0.5, output=True),
        "out-generic": NOBODY,
    }
    report = LeakScorer(FakeEmbedder(vectors)).score(outputs, training=paths, export_dir=export)

    assert (report.count, report.faces, report.training_images, report.training_faces) == (4, 3, 5, 5)
    assert report.training_clusters == 3 and report.largest_cluster_share == pytest.approx(3 / 5)
    assert report.training == "compared: 5 training images"
    # closest first; every output with a face is listed, the one without is not
    assert [m.image_id for m in report.matches] == ["out-ana", "out-ben", "out-generic"]
    worst = report.matches[0]
    assert worst.similarity == pytest.approx(0.8, abs=1e-6)
    assert (worst.training_image, worst.cluster_size) == ("train/ana-1.png", 3)
    assert worst.training_sha256 == sha256_cached(paths[0])
    assert report.max_similarity == pytest.approx(0.8, abs=1e-6)
    assert report.median_similarity == pytest.approx(0.5, abs=1e-6)
    # the clusters an output came closest to, worst first, each naming a person to look at
    assert [(c.example, c.size, c.n_matched) for c in report.clusters][:2] == [
        ("train/ana-1.png", 3, 2),  # out-generic is orthogonal to everyone: its nearest is the first face
        ("train/ben-1.png", 1, 1),
    ]


def test_one_leaking_output_sets_the_max_however_low_the_mean(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, TRAINING)
    names = [f"out-{i}" for i in range(20)]
    vectors = {**TRAINING, **{n: NOBODY for n in names[1:]}, names[0]: ANA}  # one exact copy of a training face
    report = LeakScorer(FakeEmbedder(vectors)).score(_outputs(tmp_path, names), training=paths, export_dir=export)
    assert report.max_similarity == pytest.approx(1.0)
    assert report.median_similarity == pytest.approx(0.0, abs=1e-6)
    assert report.matches[0].image_id == "out-0"


def test_no_training_export_measures_nothing_and_says_why(tmp_path: Path) -> None:
    embedder = FakeEmbedder({"out-a": ANA})
    report = LeakScorer(embedder).score(
        _outputs(tmp_path, ["out-a"]), training=None, training_note="not checked: no training export"
    )
    assert report.max_similarity is None and report.faces is None and report.training_faces is None
    assert report.not_checked == ["leak: not checked: no training export"]
    assert embedder.calls == []  # nothing embedded: there is nothing to compare against


def test_no_face_in_the_training_set_is_none_never_zero(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, {"scene-1": None, "scene-2": None})
    report = LeakScorer(FakeEmbedder({"out-a": ANA})).score(
        _outputs(tmp_path, ["out-a"]), training=paths, export_dir=export
    )
    assert report.training_faces == 0 and report.max_similarity is None and report.faces is None
    assert "leak: no face found in the training images" in report.not_checked


def test_no_face_in_the_outputs_is_none_never_zero(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, TRAINING)
    report = LeakScorer(FakeEmbedder(TRAINING)).score(_outputs(tmp_path, ["out-a"]), training=paths, export_dir=export)
    assert report.faces == 0 and report.max_similarity is None and report.median_similarity is None
    assert "leak: no face found in the outputs" in report.not_checked
    assert "leak: 1 output(s) had no detectable face and were not compared" in report.not_checked


def test_an_output_with_no_detectable_face_is_counted_when_others_match(tmp_path: Path) -> None:
    """A faceless output is not a match, and it is not silent: the report says it was not compared."""
    export, paths = _export(tmp_path, TRAINING)
    vectors = {**TRAINING, "out-ana": near(ANA, 0.8, output=True)}
    report = LeakScorer(FakeEmbedder(vectors)).score(
        _outputs(tmp_path, ["out-ana", "out-noface"]), training=paths, export_dir=export
    )
    assert [m.image_id for m in report.matches] == ["out-ana"]
    assert report.faces == 1 and report.max_similarity == pytest.approx(0.8, abs=1e-6)
    assert "leak: 1 output(s) had no detectable face and were not compared" in report.not_checked


def test_a_degenerate_output_embedding_is_reported_not_read_as_no_face(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, TRAINING)
    vectors = {**TRAINING, "out-nan": [math.nan] * 6, "out-a": NOBODY}
    report = LeakScorer(FakeEmbedder(vectors)).score(
        _outputs(tmp_path, ["out-nan", "out-a"]), training=paths, export_dir=export
    )
    assert report.faces == 1 and "leak: 1 output face(s) had a degenerate embedding" in report.not_checked


def test_only_degenerate_output_faces_are_not_called_no_face(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, TRAINING)
    vectors = {**TRAINING, "out-bad": [0.0] * 6}
    report = LeakScorer(FakeEmbedder(vectors)).score(_outputs(tmp_path, ["out-bad"]), training=paths, export_dir=export)
    assert report.faces == 0 and report.max_similarity is None and report.median_similarity is None
    assert "leak: 1 output face(s) had a degenerate embedding" in report.not_checked
    assert "leak: no usable face in the outputs" in report.not_checked
    assert "leak: no face found in the outputs" not in report.not_checked


def test_a_degenerate_training_embedding_is_reported_not_read_as_no_face(tmp_path: Path) -> None:
    # Dropped in silence, it left training_faces short with no trace (audit pack-argus-proof-8a811ec6b2).
    vectors = {"ana-1": ANA, "bad-nan": [math.nan] * 6, "bad-zero": [0.0] * 6, "scenery": None}
    export, paths = _export(tmp_path, vectors)
    note = "leak: 2 training face(s) had a degenerate embedding"
    for _ in range(2):  # the second pass reads the cache, which must keep the distinction
        report = LeakScorer(FakeEmbedder({**vectors, "out-a": ANA})).score(
            _outputs(tmp_path, ["out-a"]), training=paths, export_dir=export
        )
        assert report.training_faces == 1 and note in report.not_checked


def test_only_degenerate_training_faces_are_not_called_no_face(tmp_path: Path) -> None:
    vectors = {"bad": [0.0] * 6}
    export, paths = _export(tmp_path, vectors)
    report = LeakScorer(FakeEmbedder({**vectors, "out-a": ANA})).score(
        _outputs(tmp_path, ["out-a"]), training=paths, export_dir=export
    )
    assert "leak: no usable face in the training images" in report.not_checked
    assert "leak: no face found in the training images" not in report.not_checked


def test_an_unreadable_training_image_is_skipped_and_counted(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, {"ana-1": ANA, "broken": ANA})

    class Breaks(FakeEmbedder):
        def embed(self, image_path: Path) -> list[float] | None:
            if Path(image_path).stem == "broken":
                raise OSError("cannot identify image file")
            return super().embed(image_path)

    report = LeakScorer(Breaks({"ana-1": ANA, "out-a": ANA})).score(
        _outputs(tmp_path, ["out-a"]), training=paths, export_dir=export
    )
    assert report.training_images == 2 and report.training_faces == 1
    assert "leak: 1 training image(s) could not be read" in report.not_checked
    assert report.max_similarity == pytest.approx(1.0)


def test_a_large_export_is_sampled_evenly(tmp_path: Path) -> None:
    people = {f"p{i:02d}": [1.0, float(i), 0.0, 0.0, 0.0, 0.0] for i in range(10)}
    export, paths = _export(tmp_path, people)
    embedder = FakeEmbedder(people)
    report = LeakScorer(embedder, max_training_images=4).score([], training=paths, export_dir=export)
    assert report.training_images == 4 and report.training == "compared: 4 training images (sampled evenly from 10)"
    assert embedder.calls == ["p00", "p02", "p05", "p07"]


def test_training_embeddings_are_cached_across_runs(tmp_path: Path) -> None:
    export, paths = _export(tmp_path, TRAINING)
    embedder = FakeEmbedder(TRAINING)
    LeakScorer(embedder).score([], training=paths, export_dir=export)
    LeakScorer(embedder).score([], training=paths, export_dir=export)
    assert len(embedder.calls) == len(TRAINING)


def test_a_training_image_outside_the_export_is_named_by_file_name_only(tmp_path: Path) -> None:
    export, _ = _export(tmp_path, {})
    elsewhere = tmp_path / "host" / "secret" / "dir" / "ana-1.png"
    save_png(elsewhere, color=(1, 2, 3))
    report = LeakScorer(FakeEmbedder({"ana-1": ANA, "out-a": ANA})).score(
        _outputs(tmp_path, ["out-a"]), training=[elsewhere], export_dir=export
    )
    assert report.matches[0].training_image == "ana-1.png"
    assert str(tmp_path) not in report.model_dump_json()


def test_cluster_identities_groups_one_person_and_splits_strangers() -> None:
    import numpy as np

    rows = np.array([leak_mod._unit(v) for v in (ANA, near(ANA, 0.9), BEN, near(BEN, 0.2), near(ANA, 0.7))])
    assert cluster_identities(rows, 0.4) == [0, 0, 1, 2, 0]


def test_is_unavailable_without_the_embedder(tmp_path: Path) -> None:
    assert not LeakScorer(FakeEmbedder({}, available=False)).is_available()


def test_provenance_pins_the_weights_the_embedder_loaded() -> None:
    pins = [
        ModelRef(name="insightface:buffalo_l/w600k_r50.onnx", sha256="a" * 64),
        ModelRef(name="det", sha256="b" * 64),
    ]

    class Pinned(FakeEmbedder):
        def weight_refs(self) -> list[ModelRef]:
            return pins

    prov = LeakScorer(Pinned({})).provenance()
    assert (prov.name, prov.metric, prov.model) == ("leak", "leak", "fake-embedder")
    assert prov.model_file == pins[0] and prov.extra_files == pins[1:]


def test_the_default_leak_scorer_runs_insightface_and_is_reported() -> None:
    scorer = evaluate.default_leak_scorer()
    assert scorer.embedder.name == "insightface-buffalo_l" and scorer.uses_gpu
    assert "leak" in {s.provenance().metric for s in evaluate.all_reporting_scorers()}


# --------------------------------------------------------------------------
# the pipeline
# --------------------------------------------------------------------------


def _run_dir(tmp_path: Path, *, source_manifest: str | None) -> Path:
    spec = RunSpec(
        run_id="run-1",
        base_checkpoint="sdxl.safetensors",
        loras=[LoRASpec(name="concept.safetensors")],
        sampling=SAMPLING,
        prompt="a basketball player",
        seeds=[1, 2, 3],
        source_manifest=source_manifest,
    )
    FakeBackend().generate(spec, tmp_path / "run-1")
    return tmp_path / "run-1"


def _use_leak(monkeypatch: pytest.MonkeyPatch, vectors: dict[str, list[float] | None]) -> FakeEmbedder:
    embedder = FakeEmbedder(vectors)
    monkeypatch.setattr(evaluate, "default_scorers", list)
    monkeypatch.setattr(evaluate, "default_leak_scorer", lambda: LeakScorer(embedder))
    return embedder


def test_score_run_dir_fills_the_leak_block_against_the_training_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export, _ = _export(tmp_path, TRAINING)
    (export / "references").mkdir()
    save_png(export / "references" / "held-out.png", color=(9, 9, 9))
    embedder = _use_leak(monkeypatch, {**TRAINING, "held-out": ANA, "run-1-1": ANA, "run-1-2": NOBODY})
    report = evaluate.score_run_dir(
        _run_dir(tmp_path, source_manifest=str(export / "manifest.jsonl")), target_category="concept"
    )
    assert report.leak is not None and report.leak.training_faces == 5  # references/ is not training data
    assert "held-out" not in embedder.calls
    assert [m.image_id for m in report.leak.matches] == ["run-1-1", "run-1-2"]
    [row] = [s for s in report.scorers if s.metric == "leak"]
    assert row.model == "fake-embedder"


def test_a_run_without_a_readable_export_gets_an_unmeasured_leak_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_leak(monkeypatch, {"run-1-1": ANA})
    report = evaluate.score_run_dir(_run_dir(tmp_path, source_manifest=None))
    assert report.leak is not None and report.leak.max_similarity is None
    assert report.leak.not_checked == ["leak: not checked: no training export"]


def test_leak_runs_only_when_picked_and_available(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    export, _ = _export(tmp_path, TRAINING)
    embedder = _use_leak(monkeypatch, TRAINING)
    run_dir = _run_dir(tmp_path, source_manifest=str(export / "manifest.jsonl"))
    report = evaluate.score_run_dir(run_dir, scorers=["aesthetic"])
    assert report.leak is None and embedder.calls == []
    monkeypatch.setattr(evaluate, "default_leak_scorer", lambda: LeakScorer(FakeEmbedder({}, available=False)))
    assert evaluate.score_run_dir(run_dir).leak is None


# --------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------


def _report(leak: LeakReport | None) -> EvalReport:
    return EvalReport(
        run_id="run-1",
        aggregate=AggregateScores(n_images=10, n_groups=10, n_passed=9, pass_rate=0.9),
        verdict=Verdict(passed=True),
        leak=leak,
    )


def _match(image_id: str, similarity: float, cluster: int = 0, size: int = 1) -> LeakMatch:
    return LeakMatch(
        image_id=image_id,
        similarity=similarity,
        training_image=f"train/person-{cluster}.png",
        training_sha256="c" * 64,
        cluster=cluster,
        cluster_size=size,
    )


def _leak(*similarities: float, size: int = 1, faces: int = 10, clusters: int = 10) -> LeakReport:
    matches = [_match(f"run-1-{i}", s, size=size) for i, s in enumerate(sorted(similarities, reverse=True))]
    return LeakReport(
        count=10,
        cluster_threshold=0.4,
        training="compared: 10 training images",
        training_images=faces,
        training_faces=faces,
        training_clusters=clusters,
        faces=len(matches),
        max_similarity=matches[0].similarity if matches else None,
        median_similarity=statistics.median(similarities) if similarities else None,
        matches=matches,
    )


@pytest.mark.parametrize(
    ("leak", "why"),
    [
        (None, "no leak block"),
        (
            LeakReport(count=10, cluster_threshold=0.4, not_checked=["leak: not checked: no training export"]),
            "no training export",
        ),
        (
            LeakReport(count=10, cluster_threshold=0.4, training_images=3, training_faces=0),
            "no face found in the training",
        ),
    ],
)
def test_a_leak_gate_never_passes_when_not_measurable(leak: LeakReport | None, why: str) -> None:
    result = evaluate_acceptance(_report(leak), AcceptanceThresholds(max_leak=0.4))
    [check] = [c for c in result.checks if c.name.startswith("leak")]
    assert not result.passed and check.name == "leak_measurable" and not check.passed and why in check.detail


def test_one_output_over_the_ceiling_fails_the_run_with_face_leak() -> None:
    result = evaluate_acceptance(_report(_leak(0.62, 0.1, 0.05, size=4)), AcceptanceThresholds(max_leak=0.4))
    [check] = [c for c in result.checks if c.name == "leak_max"]
    assert not result.passed and check.code == FACE_LEAK and check.actual == 0.62 and check.threshold == 0.4
    assert "1/3 output face(s) at or over it, worst run-1-0 -> train/person-0.png" in check.detail
    assert "4 image(s)" in check.detail


def test_outputs_under_the_ceiling_pass_and_outputs_without_a_face_pass() -> None:
    under = evaluate_acceptance(_report(_leak(0.39, 0.2)), AcceptanceThresholds(max_leak=0.4))
    assert under.passed and [c.code for c in under.checks if c.name == "leak_max"] == [None]
    no_face = _leak()
    assert evaluate_acceptance(_report(no_face), AcceptanceThresholds(max_leak=0.4)).passed


def test_the_leak_gate_is_off_by_default() -> None:
    result = evaluate_acceptance(_report(None), AcceptanceThresholds())
    assert result.passed and not any(c.name.startswith("leak") for c in result.checks)


# --------------------------------------------------------------------------
# recommend
# --------------------------------------------------------------------------


def test_a_leak_of_an_over_represented_person_routes_to_curator() -> None:
    recs = recommend(_report(_leak(0.7, size=6, faces=20, clusters=10)), config=RecommendConfig(max_leak=0.4))
    [rec] = [r for r in recs if r.metric == "leak_max"]
    assert rec.stage == "curator" and rec.value == 0.7 and rec.threshold == 0.4 and "over-represented" in rec.issue


def test_a_leak_of_a_rarely_seen_person_routes_to_forge() -> None:
    recs = recommend(_report(_leak(0.7, size=1, faces=20, clusters=10)), config=RecommendConfig(max_leak=0.4))
    assert [r.stage for r in recs if r.metric == "leak_max"] == ["forge"]


def test_recommend_says_nothing_about_leak_when_off_unmeasured_or_clean() -> None:
    assert not [r for r in recommend(_report(_leak(0.9))) if r.metric == "leak_max"]
    assert not [r for r in recommend(_report(None), config=RecommendConfig(max_leak=0.4)) if r.metric == "leak_max"]
    assert not [
        r for r in recommend(_report(_leak(0.3)), config=RecommendConfig(max_leak=0.4)) if r.metric == "leak_max"
    ]


def test_from_acceptance_carries_the_leak_ceiling() -> None:
    assert RecommendConfig.from_acceptance(AcceptanceThresholds(max_leak=0.45)).max_leak == 0.45


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_gate_max_leak_rejects_a_leaking_run(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    path.write_text(_report(_leak(0.62, 0.1)).model_dump_json(), encoding="utf-8")
    result = runner.invoke(app, ["gate", str(path), "--max-leak", "0.4"])
    assert result.exit_code == 1 and "[FAIL] leak_max (face_leak): worst output face 0.620 >= 0.400" in result.output
    assert runner.invoke(app, ["gate", str(path), "--max-leak", "0.7"]).exit_code == 0


def test_gate_max_leak_fails_a_report_without_a_leak_block(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    path.write_text(_report(None).model_dump_json(), encoding="utf-8")
    result = runner.invoke(app, ["gate", str(path), "--max-leak", "0.4"])
    assert result.exit_code == 1 and "[FAIL] leak_measurable: leak gate not measurable: no leak block" in result.output


def test_report_digest_has_a_leak_line(tmp_path: Path) -> None:
    from argus_proof.reports import ReportStore

    ReportStore(tmp_path / "reports").save(_report(_leak(0.62, 0.1)))
    result = runner.invoke(app, ["report", "run-1", "--reports-dir", str(tmp_path / "reports")])
    assert result.exit_code == 0, result.output
    assert (
        "  leak: worst output face 0.62 (median 0.36) to a training face: run-1-0 -> train/person-0.png"
        in result.output
    )
