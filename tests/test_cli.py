from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from argus_proof.cli import app
from argus_proof.models import AggregateScores, EvalReport, MetricScores, Verdict

runner = CliRunner()


def test_serve_binds_loopback_unless_a_host_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    bound: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: bound.update(kw))
    monkeypatch.setattr("argus_proof.server.create_app", lambda **kw: object())
    plain = runner.invoke(app, ["serve", "--port", "9"])
    assert plain.exit_code == 0 and bound["host"] == "127.0.0.1"
    bound.clear()
    wider = runner.invoke(app, ["serve", "--port", "9", "--host", "0.0.0.0"])
    assert wider.exit_code == 0 and bound["host"] == "0.0.0.0"


def test_serve_bounds_the_graceful_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """An open /run/stream must not hold a stop open without limit (uvicorn's default)."""
    import uvicorn

    bound: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda application, **kw: bound.update(kw))
    monkeypatch.setattr("argus_proof.server.create_app", lambda **kw: object())
    monkeypatch.delenv("ARGUS_PROOF_GRACEFUL_TIMEOUT", raising=False)
    assert runner.invoke(app, ["serve"]).exit_code == 0 and bound["timeout_graceful_shutdown"] == 5
    assert runner.invoke(app, ["serve", "--graceful-timeout", "2"]).exit_code == 0
    assert bound["timeout_graceful_shutdown"] == 2
    monkeypatch.setenv("ARGUS_PROOF_GRACEFUL_TIMEOUT", "7")
    assert runner.invoke(app, ["serve"]).exit_code == 0 and bound["timeout_graceful_shutdown"] == 7
    assert runner.invoke(app, ["serve", "--graceful-timeout", "-1"]).exit_code != 0


def test_help_lists_verbs() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    # The name opening a row of the Commands panel, not a substring anywhere in the help: "run" or "score" in another
    # verb's description would pass for a verb that is gone (audit pack-argus-proof-a015fbde55). Option rows
    # (--help) start with a dash and are not names.
    # Colour codes stripped first: Rich colours the help when it sees CI (GITHUB_ACTIONS).
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    listed = set(re.findall(r"^[^\w-]*([a-z][\w-]*)\s{2,}\S", plain, re.MULTILINE))
    for verb in ("inspect", "run", "score", "report", "gate", "recommend", "experiment", "explore", "schema", "serve"):
        assert verb in listed, verb
    assert "audit" not in listed  # a verb that doesn't exist is not found


def _write_report(path: Path, *, n_passed: int, n_groups: int, pass_rate: float) -> None:
    report = EvalReport(
        run_id="run-1",
        aggregate=AggregateScores(
            n_images=n_groups, n_groups=n_groups, n_passed=n_passed, pass_rate=pass_rate, means=MetricScores()
        ),
        verdict=Verdict(passed=pass_rate >= 0.75),
    )
    path.write_text(report.model_dump_json(), encoding="utf-8")


def test_gate_accepts_and_exits_zero(tmp_path: Path) -> None:
    report = tmp_path / "eval_report.json"
    _write_report(report, n_passed=90, n_groups=100, pass_rate=0.9)
    result = runner.invoke(app, ["gate", str(report), "--min-pass-rate", "0.75"])
    assert result.exit_code == 0
    assert "ACCEPTED" in result.output


def test_gate_rejects_and_exits_one(tmp_path: Path) -> None:
    report = tmp_path / "eval_report.json"
    _write_report(report, n_passed=40, n_groups=100, pass_rate=0.4)
    result = runner.invoke(app, ["gate", str(report), "--min-pass-rate", "0.75"])
    assert result.exit_code == 1
    assert "REJECTED" in result.output


def test_gate_min_likeness(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    report = EvalReport(
        run_id="run-1",
        aggregate=AggregateScores(
            n_images=4, n_groups=4, n_passed=4, pass_rate=1.0, means=MetricScores(identity=0.0, likeness=0.62)
        ),
        verdict=Verdict(passed=True),
    )
    path.write_text(report.model_dump_json(), encoding="utf-8")
    ok = runner.invoke(app, ["gate", str(path), "--min-likeness", "0.6"])
    assert ok.exit_code == 0 and "[PASS] likeness_mean: likeness mean 0.620 >= 0.600" in ok.output
    low = runner.invoke(app, ["gate", str(path), "--min-likeness", "0.7"])
    assert low.exit_code == 1 and "[FAIL] likeness_mean" in low.output


def test_gate_unreadable_report_exits_two(tmp_path: Path) -> None:
    result = runner.invoke(app, ["gate", str(tmp_path / "nope.json")])
    assert result.exit_code == 2


def test_gate_invalid_confidence_exits_two_cleanly(tmp_path: Path) -> None:
    report = tmp_path / "eval_report.json"
    _write_report(report, n_passed=90, n_groups=100, pass_rate=0.9)
    result = runner.invoke(app, ["gate", str(report), "--confidence", "1.0"])
    assert result.exit_code == 2  # clean exit, not an unhandled traceback


def test_recommend_prints_routed_suggestions(tmp_path: Path) -> None:
    from argus_proof.models import AggregateScores, EvalReport, MetricScores, Verdict

    report = tmp_path / "eval_report.json"
    low_identity = EvalReport(
        run_id="run-1",
        aggregate=AggregateScores(n_images=1, n_groups=1, n_passed=0, pass_rate=0.0, means=MetricScores(identity=0.2)),
        verdict=Verdict(passed=False),
    )
    report.write_text(low_identity.model_dump_json(), encoding="utf-8")
    result = runner.invoke(app, ["recommend", str(report)])
    assert result.exit_code == 0
    assert "forge" in result.output  # low identity routes to forge


def test_recommend_unreadable_exits_two(tmp_path: Path) -> None:
    result = runner.invoke(app, ["recommend", str(tmp_path / "nope.json")])
    assert result.exit_code == 2
    assert "cannot read EvalReport" in result.output


def test_recommend_healthy_reports_nothing_actionable(tmp_path: Path) -> None:
    from argus_proof.models import AggregateScores, EvalReport, MetricScores, Verdict

    report = tmp_path / "eval_report.json"
    healthy = EvalReport(
        run_id="run-1",
        aggregate=AggregateScores(
            n_images=1,
            n_groups=1,
            n_passed=1,
            pass_rate=1.0,
            means=MetricScores(identity=0.9, clip_score=0.9, aesthetic=0.9),
            diversity=0.9,
        ),
        verdict=Verdict(passed=True),
    )
    report.write_text(healthy.model_dump_json(), encoding="utf-8")
    result = runner.invoke(app, ["recommend", str(report)])
    assert result.exit_code == 0
    assert "nothing actionable" in result.output


def _write_matrix(path: Path, *, seconds_per_image: float = 6.0) -> None:
    matrix = {
        "base_checkpoints": ["sdxl.safetensors"],
        "step_configs": [
            {
                "name": "quality",
                "sampling": {
                    "sampler": "dpmpp_2m",
                    "scheduler": "karras",
                    "steps": 30,
                    "cfg": 7.0,
                    "clip_skip": 2,
                    "width": 1024,
                    "height": 1024,
                },
            }
        ],
        "lora_checkpoints": ["e10.safetensors"],
        "lora_weights": [1.0],
        "seeds": [1, 2],
        "seconds_per_image": seconds_per_image,
    }
    path.write_text(json.dumps(matrix), encoding="utf-8")


def _export_with_prompt(tmp_path: Path) -> Path:
    export = tmp_path / "export"
    export.mkdir()
    (export / "img.txt").write_text("a photo of sks person", encoding="utf-8")
    return export


def test_experiment_reports_cost_estimate(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.json"
    _write_matrix(matrix)
    export = _export_with_prompt(tmp_path)
    result = runner.invoke(app, ["experiment", str(matrix), "--export", str(export)])
    assert result.exit_code == 0
    assert "1 cells" in result.output
    assert "GPU-hours" in result.output


def test_experiment_over_budget_exits_one(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.json"
    _write_matrix(matrix, seconds_per_image=1000.0)
    export = _export_with_prompt(tmp_path)
    result = runner.invoke(app, ["experiment", str(matrix), "--export", str(export), "--max-gpu-hours", "0.001"])
    assert result.exit_code == 1
    assert "cannot expand experiment" in result.output


def test_experiment_unreadable_matrix_exits_two(tmp_path: Path) -> None:
    export = _export_with_prompt(tmp_path)
    result = runner.invoke(app, ["experiment", str(tmp_path / "nope.json"), "--export", str(export)])
    assert result.exit_code == 2


def test_explore_without_fiftyone_exits_two(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    # When the [fiftyone] extra is absent, the verb should exit 2 with an install hint
    # (not crash). Force is_available() False so the test is deterministic in CI.
    import argus_proof.explore as fo_explore

    monkeypatch.setattr(fo_explore, "is_available", lambda: False)
    result = runner.invoke(app, ["explore", str(tmp_path / "r.json"), "--images", str(tmp_path)])
    assert result.exit_code == 2
    assert "fiftyone extra" in result.output


# ---------------------------------------------------------------------------
# run / score / report / inspect — the executing eval verbs
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_backend(monkeypatch):  # noqa: ANN201
    """Route the run verb's backend construction to the in-memory FakeBackend."""
    from fakebackend import FakeBackend

    import argus_proof.evaluate as evaluate

    backend = FakeBackend()
    monkeypatch.setattr(evaluate, "backend_from_env", lambda *a, **k: backend)
    return backend


def _run_grid(tmp_path: Path) -> tuple[Path, Path]:
    """Invoke `run` against a one-prompt export; return (runs_root, run_dir)."""
    export = _export_with_prompt(tmp_path)
    out = tmp_path / "runs"
    result = runner.invoke(
        app,
        [
            "run",
            "subject.safetensors",
            str(export),
            "--checkpoint",
            "sdxl.safetensors",
            "--out",
            str(out),
            "--seed",
            "1",
            "--seed",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    run_dirs = [p for p in out.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return out, run_dirs[0]


def test_run_generates_grid_and_manifest(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    _, run_dir = _run_grid(tmp_path)
    assert (run_dir / "manifest.json").is_file()
    assert len(list(run_dir.glob("*.png"))) == 2
    (spec,) = fake_backend.generated
    assert spec.loras[0].name == "subject.safetensors"
    assert spec.prompt == "a photo of sks person"


def test_run_explicit_prompt_skips_export_captions(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    export = _export_with_prompt(tmp_path)
    result = runner.invoke(
        app,
        [
            "run",
            "l.safetensors",
            str(export),
            "-c",
            "ckpt.safetensors",
            "--out",
            str(tmp_path / "r"),
            "--prompt",
            "override",
        ],
    )
    assert result.exit_code == 0, result.output
    assert fake_backend.generated[0].prompt == "override"


def _run_with(tmp_path: Path, checkpoint: str, *extra: str) -> None:
    export = tmp_path / "export"
    if not export.is_dir():
        export = _export_with_prompt(tmp_path)
    args = ["run", "l.safetensors", str(export), "-c", checkpoint, "--out", str(tmp_path / "r"), *extra]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output


def test_run_passes_vae_and_text_encoders_through(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    # --vae used to stop at the CLI; it and --text-encoder now reach the spec the backend renders (#77).
    _run_with(tmp_path, "sdxl.safetensors", "--vae", "sdxl_vae.safetensors")
    assert (fake_backend.generated[0].vae, fake_backend.generated[0].text_encoders) == ("sdxl_vae.safetensors", [])
    fake_backend.generated.clear()
    _run_with(tmp_path, "flux/f.safetensors")  # Flux's defaults
    spec = fake_backend.generated[0]
    assert (spec.vae, spec.text_encoders) == ("ae.safetensors", ["t5xxl_fp8_e4m3fn.safetensors", "clip_l.safetensors"])
    fake_backend.generated.clear()
    _run_with(
        tmp_path,
        "flux/f.safetensors",
        "--text-encoder",
        "t5xxl_fp16.safetensors",
        "--text-encoder",
        "clip_l.safetensors",
    )
    assert fake_backend.generated[0].text_encoders == ["t5xxl_fp16.safetensors", "clip_l.safetensors"]


def test_run_empty_export_exits_one(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    empty = tmp_path / "empty"
    empty.mkdir()
    result = runner.invoke(
        app, ["run", "l.safetensors", str(empty), "-c", "c.safetensors", "--out", str(tmp_path / "r")]
    )
    assert result.exit_code == 1
    assert "no prompts" in result.output


def test_run_bad_prefix_exits_two(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    export = _export_with_prompt(tmp_path)
    result = runner.invoke(
        app, ["run", "l", str(export), "-c", "c", "--out", str(tmp_path / "r"), "--run-prefix", "../evil"]
    )
    assert result.exit_code == 2
    assert "run-prefix" in result.output


def test_score_then_report_round_trip(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    _, run_dir = _run_grid(tmp_path)
    reports = tmp_path / "reports"

    scored = runner.invoke(app, ["score", str(run_dir), "--reports-dir", str(reports)])
    assert scored.exit_code == 0, scored.output
    assert "pass rate" in scored.output
    assert len(list(reports.glob("*.json"))) == 1

    listed = runner.invoke(app, ["report", "--reports-dir", str(reports)])
    assert listed.exit_code == 0
    assert run_dir.name in listed.output

    detail = runner.invoke(app, ["report", run_dir.name, "--reports-dir", str(reports), "--json"])
    assert detail.exit_code == 0
    assert json.loads(detail.output)["run_id"] == run_dir.name


def test_score_missing_run_dir_exits_one(tmp_path: Path) -> None:
    result = runner.invoke(app, ["score", str(tmp_path / "nope")])
    assert result.exit_code == 1
    assert "manifest.json" in result.output


def test_report_unknown_run_exits_two(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", "ghost", "--reports-dir", str(tmp_path)])
    assert result.exit_code == 2
    assert "ghost" in result.output


def test_inspect_run_and_export_dirs(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    _, run_dir = _run_grid(tmp_path)
    inspected = runner.invoke(app, ["inspect", str(run_dir)])
    assert inspected.exit_code == 0, inspected.output
    assert "sdxl.safetensors" in inspected.output
    assert "2 image(s)" in inspected.output

    export = tmp_path / "export"  # created by _run_grid
    inspected = runner.invoke(app, ["inspect", str(export)])
    assert inspected.exit_code == 0
    assert "1 base prompt(s)" in inspected.output


def test_inspect_a_failed_run_dir_says_it_failed(tmp_path: Path) -> None:
    from argus_proof.backends.base import mark_failed

    mark_failed(tmp_path, "proof-x", "ComfyUI stalled")
    result = runner.invoke(app, ["inspect", str(tmp_path)])
    assert result.exit_code == 2
    assert "failed to generate" in result.output
    assert "ComfyUI stalled" in result.output


def test_inspect_unrecognised_dir_exits_two(tmp_path: Path) -> None:
    result = runner.invoke(app, ["inspect", str(tmp_path)])
    assert result.exit_code == 2


def test_cli_logs_go_to_stderr_so_json_stdout_stays_clean(capsys) -> None:  # noqa: ANN001
    import structlog

    from argus_proof.cli import _cli

    try:
        _cli(verbose=False)
        structlog.get_logger().warning("backend.fallback")
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "backend.fallback" in captured.err
    finally:
        structlog.reset_defaults()


def test_run_with_a_missing_export_exits_one_without_a_traceback(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["run", "l.safetensors", str(tmp_path / "nope"), "-c", "c.safetensors", "--out", str(tmp_path / "r")]
    )
    assert result.exit_code == 1
    assert "does not exist" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_experiment_with_a_missing_export_exits_one(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.json"
    _write_matrix(matrix)
    result = runner.invoke(app, ["experiment", str(matrix), "--export", str(tmp_path / "nope")])
    assert result.exit_code == 1
    assert "cannot expand experiment" in result.output


def test_explore_refuses_to_replace_an_existing_dataset(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    import argus_proof.explore as fo_explore

    report = tmp_path / "r.json"
    report.write_text(
        EvalReport(
            run_id="run-1",
            aggregate=AggregateScores(n_images=0, n_passed=0, pass_rate=0.0, means=MetricScores()),
            verdict=Verdict(passed=False),
        ).model_dump_json(),
        encoding="utf-8",
    )
    built: list[bool] = []
    monkeypatch.setattr(fo_explore, "is_available", lambda: True)
    monkeypatch.setattr(fo_explore, "dataset_exists", lambda name: True)
    monkeypatch.setattr(fo_explore, "to_fiftyone_dataset", lambda *a, **kw: built.append(kw["overwrite"]))
    result = runner.invoke(app, ["explore", str(report), "--images", str(tmp_path), "--name", "triage"])
    assert result.exit_code == 2 and "--overwrite" in result.output
    assert built == []


def test_explore_keeps_an_existing_dataset_it_was_not_told_to_replace(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """With a FiftyOne database that already holds the --name dataset, explore must not rebuild it over its triage
    tags unless --overwrite is given (audit pack-argus-proof-f5ed3ab74a)."""
    import sys
    import types

    import argus_proof.explore as fo_explore

    report = tmp_path / "r.json"
    report.write_text(
        EvalReport(
            run_id="run-1",
            aggregate=AggregateScores(n_images=0, n_passed=0, pass_rate=0.0, means=MetricScores()),
            verdict=Verdict(passed=False),
        ).model_dump_json(),
        encoding="utf-8",
    )
    fake_fiftyone = types.ModuleType("fiftyone")
    fake_fiftyone.dataset_exists = lambda name: name == "triage"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fiftyone", fake_fiftyone)
    monkeypatch.setattr(fo_explore, "is_available", lambda: True)
    replaced: list[object] = []

    class FakeDataset(list):
        name = "triage"

    def rebuild(*a: object, **kw: object) -> FakeDataset:
        replaced.append(kw.get("overwrite"))
        return FakeDataset()

    monkeypatch.setattr(fo_explore, "to_fiftyone_dataset", rebuild)
    args = ["explore", str(report), "--images", str(tmp_path), "--name", "triage", "--no-launch"]

    # Refused by the guard, not by a crash on the way to it.
    result = runner.invoke(app, args)
    assert isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 2
    assert "already exists" in result.output and "--overwrite" in result.output
    assert replaced == []

    # Positive control: the same setup with --overwrite does rebuild it, so the guard is what stopped it above.
    result = runner.invoke(app, [*args, "--overwrite"])
    assert result.exit_code == 0, result.output
    assert replaced == [True]


def test_a_failed_ingest_prints_a_retry_command_that_pastes_as_is(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The retry line is the only way back to the App's tags: a path or name with a space or shell character must
    survive the paste (audit pack-argus-proof-868f096fcb)."""
    import shlex

    import argus_proof.explore as fo_explore

    root = tmp_path / "my runs; $HOME"
    root.mkdir()
    report = _explore_report(root)
    ingest = root / "ingested report.json"
    dataset = _FakeDataset("triage 'two'")
    monkeypatch.setattr(fo_explore, "is_available", lambda: True)
    monkeypatch.setattr(fo_explore, "dataset_exists", lambda name: False)
    monkeypatch.setattr(fo_explore, "to_fiftyone_dataset", lambda *a, **kw: dataset)

    def broken(ds, rep, rater=None):  # noqa: ANN001, ANN202
        raise OSError("database gone")

    monkeypatch.setattr(fo_explore, "ingest_from_dataset", broken)
    args = ["explore", str(report), "--images", str(root), "--name", dataset.name, "--no-launch"]
    result = runner.invoke(app, [*args, "--ingest", str(ingest), "--rater", "a b"])
    assert result.exit_code == 2
    line = next(ln for ln in result.output.splitlines() if ln.strip().startswith("argus-proof explore"))
    assert shlex.split(line) == [
        "argus-proof",
        *args[:-1],
        "--resume",
        "--no-launch",
        "--ingest",
        str(ingest),
        "--rater",
        "a b",
    ]


class _FakeDataset:
    """Stands in for a fiftyone.Dataset: a name, a length and a ``persistent`` flag."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.persistent = False

    def __len__(self) -> int:
        return 0


def _explore_report(tmp_path: Path) -> Path:
    report = tmp_path / "r.json"
    report.write_text(
        EvalReport(
            run_id="run-1",
            aggregate=AggregateScores(n_images=0, n_passed=0, pass_rate=0.0, means=MetricScores()),
            verdict=Verdict(passed=False),
        ).model_dump_json(),
        encoding="utf-8",
    )
    return report


def test_a_failed_ingest_keeps_the_tags_and_says_how_to_recover_them(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    import argus_proof.explore as fo_explore

    report = _explore_report(tmp_path)
    ingest = tmp_path / "ingested.json"
    ingest.write_text('{"previous": "ingest"}\n', encoding="utf-8")
    dataset = _FakeDataset("triage")
    monkeypatch.setattr(fo_explore, "is_available", lambda: True)
    monkeypatch.setattr(fo_explore, "dataset_exists", lambda name: False)
    monkeypatch.setattr(fo_explore, "to_fiftyone_dataset", lambda *a, **kw: dataset)
    monkeypatch.setattr(fo_explore, "ingest_from_dataset", lambda ds, rep, rater=None: rep)

    def full_disk(self, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        open(self, "w").close()  # noqa: PTH123, SIM115 - opening for write truncates, then the disk is full
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", full_disk)
    result = runner.invoke(
        app,
        ["explore", str(report), "--images", str(tmp_path), "--name", "triage", "--no-launch", "--ingest", str(ingest)],
    )
    monkeypatch.undo()
    assert result.exit_code == 2
    # The App's tags live only in the dataset: it must outlive this process...
    assert dataset.persistent is True
    # ...and the error must say how to fold them back in without rebuilding it.
    assert "'triage'" in result.output and "--resume" in result.output
    # A failed write never truncates the previous ingest.
    assert ingest.read_text(encoding="utf-8") == '{"previous": "ingest"}\n'


class _InterruptedSession:
    """A FiftyOne session whose blocking wait ends the way a user usually stops it, or with *error*."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def wait(self) -> None:
        raise self.error


def _explore_with_ingest(tmp_path: Path, monkeypatch, session, ingest_from=None):  # noqa: ANN001, ANN202
    import argus_proof.explore as fo_explore

    report = _explore_report(tmp_path)
    ingest = tmp_path / "ingested.json"
    dataset = _FakeDataset("explore-auto")  # no --name: a non-persistent dataset FiftyOne deletes on shutdown
    monkeypatch.setattr(fo_explore, "is_available", lambda: True)
    monkeypatch.setattr(fo_explore, "dataset_exists", lambda name: False)
    monkeypatch.setattr(fo_explore, "image_paths_from_dir", lambda d: {})
    monkeypatch.setattr(fo_explore, "to_fiftyone_dataset", lambda *a, **kw: dataset)
    monkeypatch.setattr(fo_explore, "launch_app", lambda ds: session)
    monkeypatch.setattr(fo_explore, "ingest_from_dataset", ingest_from or (lambda ds, rep, rater=None: rep))
    result = runner.invoke(app, ["explore", str(report), "--images", str(tmp_path), "--ingest", str(ingest)])
    return result, dataset, ingest


def test_ctrl_c_on_the_app_wait_still_ingests_the_tags(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Ctrl-C ends a blocking FiftyOne session: it must not skip --ingest and lose the App's tags with a
    non-persistent dataset (audit pack-argus-proof-0595610226)."""
    result, _, ingest = _explore_with_ingest(tmp_path, monkeypatch, _InterruptedSession(KeyboardInterrupt()))
    assert result.exit_code == 0, result.output
    assert EvalReport.model_validate_json(ingest.read_text(encoding="utf-8")).run_id == "run-1"


def test_an_unexpected_error_on_the_app_wait_keeps_the_dataset(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    result, dataset, ingest = _explore_with_ingest(tmp_path, monkeypatch, _InterruptedSession(RuntimeError("ws")))
    assert result.exit_code != 0
    assert dataset.persistent is True
    assert "--resume" in result.output and not ingest.exists()


def test_ctrl_c_during_ingest_keeps_the_dataset(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    class _Closed:
        def wait(self) -> None:
            return None

    def interrupted(ds, rep, rater=None):  # noqa: ANN001, ANN202
        raise KeyboardInterrupt

    result, dataset, _ = _explore_with_ingest(tmp_path, monkeypatch, _Closed(), interrupted)
    assert result.exit_code != 0
    assert dataset.persistent is True and "--resume" in result.output


def test_resume_reingests_an_existing_dataset_without_rebuilding_it(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    import argus_proof.explore as fo_explore

    report = _explore_report(tmp_path)
    ingest = tmp_path / "ingested.json"
    dataset = _FakeDataset("triage")
    built: list[object] = []
    ingested_from: list[object] = []
    monkeypatch.setattr(fo_explore, "is_available", lambda: True)
    monkeypatch.setattr(fo_explore, "dataset_exists", lambda name: True)
    monkeypatch.setattr(fo_explore, "to_fiftyone_dataset", lambda *a, **kw: built.append(kw))
    monkeypatch.setattr(fo_explore, "load_dataset", lambda name: dataset if name == "triage" else None)

    def ingest_from(ds, rep, rater=None):  # noqa: ANN001, ANN202
        ingested_from.append(ds)
        return rep

    monkeypatch.setattr(fo_explore, "ingest_from_dataset", ingest_from)
    args = ["explore", str(report), "--images", str(tmp_path), "--name", "triage", "--resume", "--no-launch"]
    result = runner.invoke(app, [*args, "--ingest", str(ingest)])
    assert result.exit_code == 0, result.output
    assert built == []  # never rebuilt, so the App's tags are still there to read
    assert ingested_from == [dataset]
    assert EvalReport.model_validate_json(ingest.read_text(encoding="utf-8")).run_id == "run-1"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".ingested.json")]  # no temp file left behind


def test_resume_needs_a_name_and_refuses_overwrite(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    import argus_proof.explore as fo_explore

    report = _explore_report(tmp_path)
    monkeypatch.setattr(fo_explore, "is_available", lambda: True)
    monkeypatch.setattr(fo_explore, "dataset_exists", lambda name: False)
    base = ["explore", str(report), "--images", str(tmp_path), "--resume"]
    assert runner.invoke(app, base).exit_code == 2
    assert runner.invoke(app, [*base, "--name", "triage", "--overwrite"]).exit_code == 2
    missing = runner.invoke(app, [*base, "--name", "triage"])
    assert missing.exit_code == 2 and "no FiftyOne dataset" in missing.output


# --------------------------------------------------------------------------
# One failed run doesn't abort the grid (#100)
# --------------------------------------------------------------------------


@pytest.fixture
def flaky_backend(monkeypatch):  # noqa: ANN201
    """A FakeBackend whose first weight (w00) fails after writing one image."""
    from fakebackend import FakeBackend, save_png

    import argus_proof.evaluate as evaluate
    from argus_proof.backends import BackendTimeout

    class Flaky(FakeBackend):
        def generate(self, spec, out_dir, progress=None):  # noqa: ANN001, ANN201
            if "-w00-" in spec.run_id:
                self.generated.append(spec)
                save_png(out_dir / f"{spec.run_id}-1.png")
                raise BackendTimeout("ComfyUI run for seed 2 did not finish within 600.0s")
            return super().generate(spec, out_dir, progress)

    backend = Flaky()
    monkeypatch.setattr(evaluate, "backend_from_env", lambda *a, **k: backend)
    return backend


def _run_sweep(tmp_path: Path, *extra: str):  # noqa: ANN202
    export = _export_with_prompt(tmp_path)
    out = tmp_path / "runs"
    args = ["run", "subject.safetensors", str(export), "-c", "sdxl.safetensors", "-o", str(out)]
    return out, runner.invoke(app, [*args, "-w", "0", "-w", "1", "-s", "1", "-s", "2", *extra])


def test_a_failed_run_is_recorded_and_the_grid_carries_on(tmp_path: Path, flaky_backend) -> None:  # noqa: ANN001
    out, result = _run_sweep(tmp_path)

    assert result.exit_code == 1
    assert len(flaky_backend.generated) == 2  # the second weight still ran
    failed_dir, ok_dir = sorted(p for p in out.iterdir() if p.is_dir())
    assert not (failed_dir / "manifest.json").exists()
    record = json.loads((failed_dir / "failed.json").read_text())
    assert record["run_id"] == failed_dir.name
    assert "did not finish" in record["error"]
    assert (ok_dir / "manifest.json").is_file()
    assert "1 of 2 run(s) failed" in result.output
    assert f"score with: argus-proof score {ok_dir}" in result.output

    scored = runner.invoke(app, ["score", str(failed_dir), "--no-save"])
    assert scored.exit_code == 1
    assert "failed to generate" in scored.output


def test_fail_fast_stops_at_the_first_failed_run(tmp_path: Path, flaky_backend) -> None:  # noqa: ANN001
    _, result = _run_sweep(tmp_path, "--fail-fast")

    assert result.exit_code == 1
    assert len(flaky_backend.generated) == 1
    assert "1 not attempted (--fail-fast)" in result.output


def test_a_rerun_that_fails_drops_the_stale_manifest(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    from argus_proof.backends.base import clear_failed, mark_failed

    _, run_dir = _run_grid(tmp_path)
    mark_failed(run_dir, run_dir.name, "boom")
    assert not (run_dir / "manifest.json").exists()
    clear_failed(run_dir)
    assert not (run_dir / "failed.json").exists()


# --------------------------------------------------------------------------
# score says when a default scorer can't run (#99)
# --------------------------------------------------------------------------


def test_score_warns_about_unavailable_scorers(tmp_path: Path, fake_backend, monkeypatch) -> None:  # noqa: ANN001
    import argus_proof.evaluate as evaluate

    monkeypatch.setattr(evaluate, "unavailable_metrics", lambda: ["identity", "aesthetic"])
    _, run_dir = _run_grid(tmp_path)

    result = runner.invoke(app, ["score", str(run_dir), "--no-save"])
    assert result.exit_code == 0, result.output
    assert "warning: no scorer available for identity, aesthetic" in result.output


def test_require_scorers_refuses_a_run_missing_one(tmp_path: Path, fake_backend, monkeypatch) -> None:  # noqa: ANN001
    import argus_proof.evaluate as evaluate

    monkeypatch.setattr(evaluate, "unavailable_metrics", lambda: ["aesthetic"])
    _, run_dir = _run_grid(tmp_path)

    refused = runner.invoke(app, ["score", str(run_dir), "--no-save", "--require-scorers", "identity,aesthetic"])
    assert refused.exit_code == 2
    assert "required scorer(s) unavailable: aesthetic" in refused.output

    allowed = runner.invoke(app, ["score", str(run_dir), "--no-save", "--require-scorers", "duplicate"])
    assert allowed.exit_code == 0, allowed.output


def test_require_scorers_refuses_a_metric_that_scorers_left_out(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["score", str(tmp_path), "--no-save", "--require-scorers", "identity", "--scorers", "likeness"]
    )
    assert result.exit_code == 2
    assert "required scorer(s) not selected: identity" in result.output


@pytest.mark.parametrize(
    ("category", "refs", "metrics", "expected"),
    [
        ("setting", "full", "identity", ["identity (--target-category is setting"]),
        ("identity", None, "identity,likeness", ["identity (no --references)", "likeness (no --references)"]),
        ("setting", None, "likeness", ["likeness (no --references)"]),
        ("identity", "empty", "likeness", ["likeness (no images under"]),
    ],
)
def test_require_scorers_refuses_a_metric_the_inputs_cannot_produce(
    tmp_path: Path,
    fake_backend: object,
    monkeypatch: pytest.MonkeyPatch,
    category: str,
    refs: str | None,
    metrics: str,
    expected: list[str],
) -> None:
    import argus_proof.evaluate as evaluate

    monkeypatch.setattr(evaluate, "unavailable_metrics", lambda: [])
    _, run_dir = _run_grid(tmp_path)
    args = ["score", str(run_dir), "--no-save", "--require-scorers", metrics, "--target-category", category]
    if refs:
        ref_dir = tmp_path / "refs"
        ref_dir.mkdir()
        if refs == "full":
            (ref_dir / "r0.png").write_bytes(b"held out")
        args += ["--references", str(ref_dir)]
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "required scorer(s) cannot measure this run" in result.output
    assert all(text in result.output for text in expected)


def test_require_scorers_accepts_likeness_with_references_on_a_setting(
    tmp_path: Path,
    fake_backend,
    monkeypatch,  # noqa: ANN001
) -> None:
    import argus_proof.evaluate as evaluate

    monkeypatch.setattr(evaluate, "unavailable_metrics", lambda: [])
    scored: list[list[Path]] = []

    def stop(run_dir: Path, *, references: list[Path], **_kw: object) -> None:
        scored.append(references)
        raise evaluate.EvaluateError("scoring reached")

    monkeypatch.setattr(evaluate, "score_run_dir", stop)
    _, run_dir = _run_grid(tmp_path)
    ref = tmp_path / "refs" / "r0.png"
    ref.parent.mkdir()
    ref.write_bytes(b"held out")
    args = ["score", str(run_dir), "--no-save", "--require-scorers", "likeness", "--target-category", "setting"]
    result = runner.invoke(app, [*args, "--references", str(ref.parent)])
    assert result.exit_code == 1 and "scoring reached" in result.output
    assert scored == [[ref]]


def test_require_scorers_rejects_an_unknown_metric(tmp_path: Path) -> None:
    result = runner.invoke(app, ["score", str(tmp_path), "--require-scorers", "vibes"])
    assert result.exit_code == 2
    assert "unknown metric(s) for --require-scorers: vibes" in result.output


# --------------------------------------------------------------------------
# pose: --require-scorers pose, the gate flags, the digest line (#122)
# --------------------------------------------------------------------------


def _pose_report(path: Path, **pose: object) -> None:
    from argus_proof.models import PoseComparison, PoseReport

    fields: dict = {
        "count": 40,
        "posed": 40,
        "usable": 38,
        "comparable_share": 0.97,
        "diversity": 0.2,
        "largest_cluster_share": 0.9,
        "largest_cluster_medoids": ["run-1-4"],
    }
    fields.update(pose)
    if fields.pop("copying", False):
        fields["comparison"] = PoseComparison(
            training_frames=40,
            output_count=40,
            matched_count=40,
            reference_count=40,
            close_eligible=30,
            baseline_eligible=30,
            close_share=0.3,
            baseline_close_share=0.0,
            close_excess=0.3,
            threshold=0.04,
            n_close=9,
        )
    report = EvalReport(
        run_id="run-1",
        aggregate=AggregateScores(n_images=40, n_groups=40, n_passed=40, pass_rate=1.0, means=MetricScores()),
        verdict=Verdict(passed=True),
        pose=PoseReport(**fields),
    )
    path.write_text(report.model_dump_json(), encoding="utf-8")


def test_gate_min_pose_diversity_rejects_a_collapse_with_its_code(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    _pose_report(path)
    assert runner.invoke(app, ["gate", str(path)]).exit_code == 0  # off by default
    result = runner.invoke(app, ["gate", str(path), "--min-pose-diversity", "0.3"])
    assert result.exit_code == 1, result.output
    assert "[FAIL] pose_diversity (pose_collapse): pose diversity 0.200 < 0.300" in result.output
    assert "[FAIL] pose_largest_cluster (pose_collapse)" in result.output and "REJECTED" in result.output
    loose = runner.invoke(app, ["gate", str(path), "--min-pose-diversity", "0.1", "--max-pose-cluster-share", "0.95"])
    assert loose.exit_code == 0 and "[PASS] pose_largest_cluster: largest pose cluster 0.90 < 0.95" in loose.output


def test_gate_flags_pose_copying_without_rejecting(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    _pose_report(path, diversity=0.7, largest_cluster_share=0.2, copying=True)
    result = runner.invoke(app, ["gate", str(path), "--min-pose-diversity", "0.3"])
    assert result.exit_code == 0, result.output
    assert "[FLAG] pose_copying (pose_copying): flagged for review" in result.output and "ACCEPTED" in result.output


def test_gate_fails_an_unmeasurable_pose_block(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    _write_report(path, n_passed=90, n_groups=100, pass_rate=0.9)  # no pose block
    result = runner.invoke(app, ["gate", str(path), "--min-pose-diversity", "0.3"])
    assert result.exit_code == 1 and "[FAIL] pose_measurable: pose gate not measurable: no pose block" in result.output


def test_gate_refuses_an_out_of_range_pose_threshold(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    _pose_report(path)
    assert runner.invoke(app, ["gate", str(path), "--max-pose-cluster-share", "0"]).exit_code == 2


def test_require_scorers_pose_refuses_without_a_puppet_url(tmp_path: Path, fake_backend) -> None:  # noqa: ANN001
    _, run_dir = _run_grid(tmp_path)
    refused = runner.invoke(app, ["score", str(run_dir), "--no-save", "--require-scorers", "pose"])
    assert refused.exit_code == 2
    assert "required scorer(s) unavailable: pose" in refused.output and "PROOF_PUPPET_URL" in refused.output
    warned = runner.invoke(app, ["score", str(run_dir), "--no-save"])
    assert warned.exit_code == 0 and "pose" in warned.output.split("warning: no scorer available for", 1)[1]


def test_report_digest_has_a_pose_line(tmp_path: Path) -> None:
    from argus_proof.reports import ReportStore

    path = tmp_path / "eval_report.json"
    _pose_report(path, copying=True)
    ReportStore(tmp_path / "reports").save(EvalReport.model_validate_json(path.read_text(encoding="utf-8")))
    result = runner.invoke(app, ["report", "run-1", "--reports-dir", str(tmp_path / "reports")])
    assert result.exit_code == 0, result.output
    assert "  pose: diversity 0.20, largest cluster 0.90 (38/40 usable), close excess vs training 0.30" in result.output


def test_recommend_routes_a_pose_collapse_when_asked(tmp_path: Path) -> None:
    path = tmp_path / "eval_report.json"
    _pose_report(path)
    default = runner.invoke(app, ["recommend", str(path)])
    assert default.exit_code == 0, default.output
    assert default.output.strip()  # a real recommendation, so the absence below is not just an empty or failed run
    assert "pose collapse" not in default.output  # off by default
    result = runner.invoke(app, ["recommend", str(path), "--min-pose-diversity", "0.3"])
    assert result.exit_code == 0, result.output
    assert "[grid] pose collapse (largest cluster around run-1-4)" in result.output
    assert "[pose_diversity 0.20 vs 0.30]" in result.output


# --------------------------------------------------------------------------
# score --scorers / --target-category (#110, #106)
# --------------------------------------------------------------------------


def test_score_passes_its_scorer_selection_and_target_category(tmp_path: Path, fake_backend, monkeypatch) -> None:  # noqa: ANN001
    import argus_proof.evaluate as evaluate

    _, run_dir = _run_grid(tmp_path)
    seen: dict = {}
    real = evaluate.score_run_dir
    monkeypatch.setattr(evaluate, "score_run_dir", lambda d, **kw: seen.update(kw) or real(d, **kw))
    monkeypatch.setattr(evaluate, "unavailable_metrics", lambda: ["identity", "aesthetic", "duplicate"])

    result = runner.invoke(
        app,
        ["score", str(run_dir), "--no-save", "--scorers", "likeness,aesthetic", "--target-category", "concept"],
    )
    assert result.exit_code == 0, result.output
    assert (seen["scorers"], seen["target_category"]) == (["likeness", "aesthetic"], "concept")
    # identity wasn't picked, so it isn't missing; phash dedup always runs, so it still is.
    assert "warning: no scorer available for aesthetic, duplicate" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--scorers", "vibes"], "--scorers: unknown scorer(s): vibes"),
        (["--target-category", "vibes"], "unknown --target-category 'vibes'"),
    ],
)
def test_score_refuses_a_bad_scorer_or_category(tmp_path: Path, args: list[str], message: str) -> None:
    result = runner.invoke(app, ["score", str(tmp_path), *args])
    assert result.exit_code == 2
    assert message in result.output
