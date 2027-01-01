from __future__ import annotations

import os

import pytest

from argus_proof.models import EvalReport, GateConfig, ImageScores, MetricScores, ProofError, RejectReason
from argus_proof.reports import HitlImageUpdate, HitlRequest, ReportStore, apply_hitl, summarise_report
from argus_proof.scoring.summary import summarise


def _row(image_id: str, seed: int, *, passed: bool | None = None, group: int | None = None) -> ImageScores:
    return ImageScores(
        image_id=image_id,
        seed=seed,
        metrics=MetricScores(identity=0.9 if passed else None),
        passed=passed,
        duplicate_group=group,
    )


def _report(run_id: str = "run-1", rows: list[ImageScores] | None = None, gate: GateConfig | None = None) -> EvalReport:
    rows = rows if rows is not None else []
    gate = gate or GateConfig()
    aggregate, verdict = summarise(rows, gate=gate, n_images=len(rows))
    return EvalReport(run_id=run_id, images=rows, aggregate=aggregate, verdict=verdict)


# --- ReportStore -----------------------------------------------------------


def test_store_roundtrip_and_list(tmp_path) -> None:
    store = ReportStore(tmp_path)
    report = _report(rows=[_row("a", 1, passed=True)])
    store.save(report)

    assert store.get("run-1").run_id == "run-1"
    summaries = store.list()
    assert [s.run_id for s in summaries] == ["run-1"]
    assert summaries[0].passed is True


def test_get_missing_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        ReportStore(tmp_path).get("nope")


def test_list_empty_when_dir_absent(tmp_path) -> None:
    assert ReportStore(tmp_path / "does-not-exist").list() == []


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", ".", "..", "a\\b"])
def test_invalid_run_id_rejected(tmp_path, bad: str) -> None:
    with pytest.raises(ProofError):
        ReportStore(tmp_path)._path(bad)


def test_update_lock_refuses_symlink_outside_reports_root(tmp_path) -> None:
    reports = tmp_path / "reports"
    outside = tmp_path / "outside"
    reports.mkdir()
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (reports / ".run-1.lock").symlink_to(victim)

    with pytest.raises(ProofError, match="invalid run_id"):
        ReportStore(reports).save(_report("run-1"))
    assert victim.read_text(encoding="utf-8") == "keep"


def test_list_skips_unreadable(tmp_path) -> None:
    store = ReportStore(tmp_path)
    store.save(_report(rows=[_row("a", 1, passed=True)]))
    (tmp_path / "junk.json").write_text("{not valid json", encoding="utf-8")
    # The junk file is skipped, the real report still lists.
    assert [s.run_id for s in store.list()] == ["run-1"]


def test_delete_removes_report_and_review_cannot_resurrect_it(tmp_path) -> None:
    store = ReportStore(tmp_path)
    store.save(_report("run-1"))
    store.save(_report("run-2"))
    assert store.run_ids() == ["run-1", "run-2"]
    assert store.delete("run-1") is True
    assert store.delete("run-1") is False
    assert store.run_ids() == ["run-2"]
    # a review after the purge finds no report instead of writing it back
    with pytest.raises(FileNotFoundError):
        store.review("run-1", HitlRequest(updates=[HitlImageUpdate(image_id="a", hitl_rating=5)]))
    assert not (tmp_path / "run-1.json").exists()
    with pytest.raises(ProofError):
        store.delete("../x")


def test_concurrent_reviews_do_not_lose_updates(tmp_path) -> None:
    # Issue #34: two raters review different images at the same time; without
    # the per-run update lock one read-modify-write clobbers the other.
    import threading

    store = ReportStore(tmp_path)
    n_images = 8
    store.save(_report(rows=[_row(f"img-{i}", i, passed=None) for i in range(n_images)]))

    barrier = threading.Barrier(n_images)

    def rate(image_id: str) -> None:
        barrier.wait()
        store.review("run-1", HitlRequest(updates=[HitlImageUpdate(image_id=image_id, hitl_rating=5)]))

    threads = [threading.Thread(target=rate, args=(f"img-{i}",)) for i in range(n_images)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    final = store.get("run-1")
    assert all(img.hitl_rating == 5 for img in final.images)  # nothing lost
    assert final.verdict.passed is True


def test_summarise_report_digest() -> None:
    report = _report(rows=[_row("a", 1, passed=True), _row("b", 2, passed=None)])
    digest = summarise_report(report)
    assert digest.n_images == 2
    assert digest.n_needs_hitl == 1
    assert digest.pass_rate == pytest.approx(0.5)


# --- apply_hitl ------------------------------------------------------------


def test_hitl_rating_passes_and_records_rater() -> None:
    report = _report(rows=[_row("a", 1, passed=True), _row("b", 2, passed=None)])
    updated = apply_hitl(
        report,
        HitlRequest(rater="alice", updates=[HitlImageUpdate(image_id="b", hitl_rating=4)]),
    )
    row_b = next(r for r in updated.images if r.image_id == "b")
    assert row_b.passed is True
    assert row_b.hitl_rating == 4
    assert row_b.hitl_rater == "alice"
    # both groups now pass -> run clears the bar
    assert updated.aggregate.pass_rate == pytest.approx(1.0)
    assert updated.verdict.passed is True
    assert updated.verdict.pending is False


def test_hitl_low_rating_fails() -> None:
    report = _report(rows=[_row("a", 1, passed=None)])
    updated = apply_hitl(report, HitlRequest(updates=[HitlImageUpdate(image_id="a", hitl_rating=2)]))
    assert updated.images[0].passed is False


def test_hitl_reject_reason_fails_regardless_of_stars() -> None:
    report = _report(rows=[_row("a", 1, passed=None)])
    updated = apply_hitl(
        report,
        HitlRequest(
            updates=[HitlImageUpdate(image_id="a", hitl_rating=5, reject_reasons=[RejectReason(code="anatomy")])]
        ),
    )
    assert updated.images[0].passed is False
    assert [r.code for r in updated.images[0].reject_reasons] == ["anatomy"]


def test_hitl_rating_one_of_a_dup_group_passes_the_group() -> None:
    rows = [
        _row("a", 1, passed=True, group=0),
        _row("b", 2, passed=None, group=5),
        _row("c", 3, passed=None, group=5),  # near-dup of b
    ]
    report = _report(rows=rows)
    # two groups, one passing -> 0.5
    assert report.aggregate.pass_rate == pytest.approx(0.5)
    updated = apply_hitl(report, HitlRequest(updates=[HitlImageUpdate(image_id="b", hitl_rating=5)]))
    # rating one member passes the whole near-dup group -> both groups pass
    assert updated.aggregate.n_groups == 2
    assert updated.aggregate.pass_rate == pytest.approx(1.0)


def test_hitl_is_pure_does_not_mutate_original() -> None:
    report = _report(rows=[_row("a", 1, passed=None)])
    apply_hitl(report, HitlRequest(rater="bob", updates=[HitlImageUpdate(image_id="a", hitl_rating=5)]))
    assert report.images[0].passed is None
    assert report.images[0].hitl_rater is None


def test_hitl_can_retract_a_rating() -> None:
    # An update fully specifies the decision, so sending null/[] clears a prior
    # rating (the reviewer can un-rate) rather than being ignored.
    report = _report(rows=[_row("a", 1, passed=None)])
    rated = apply_hitl(report, HitlRequest(updates=[HitlImageUpdate(image_id="a", hitl_rating=5)]))
    assert rated.images[0].hitl_rating == 5
    cleared = apply_hitl(rated, HitlRequest(updates=[HitlImageUpdate(image_id="a", hitl_rating=None)]))
    assert cleared.images[0].hitl_rating is None  # retracted, not silently kept


def test_hitl_untouched_image_carried_through() -> None:
    report = _report(rows=[_row("a", 1, passed=None), _row("b", 2, passed=None)])
    updated = apply_hitl(report, HitlRequest(updates=[HitlImageUpdate(image_id="a", hitl_rating=5)]))
    assert next(r for r in updated.images if r.image_id == "b").passed is None


def test_retracting_a_reject_reverts_to_the_gates_auto_result() -> None:
    report = _report(rows=[_row("a", 1, passed=True)])  # identity 0.9 auto-passes
    rejected = apply_hitl(
        report, HitlRequest(updates=[HitlImageUpdate(image_id="a", reject_reasons=[RejectReason(code="artifact")])])
    )
    assert rejected.images[0].passed is False
    cleared = apply_hitl(rejected, HitlRequest(updates=[HitlImageUpdate(image_id="a")]))
    assert cleared.images[0].passed is True  # the gate's verdict, not the withdrawn human one


def test_a_review_without_a_gate_keeps_the_runs_own_gate() -> None:
    strict = GateConfig(auto_pass=0.95)  # identity 0.9 is only borderline under this gate
    report = _report(rows=[_row("a", 1, passed=None)], gate=strict).model_copy(update={"gate": strict})
    rated = apply_hitl(report, HitlRequest(updates=[HitlImageUpdate(image_id="a", hitl_rating=5)]))
    cleared = apply_hitl(rated, HitlRequest(updates=[HitlImageUpdate(image_id="a")]))
    assert cleared.gate == strict
    assert cleared.images[0].passed is None  # strict gate -> HITL; the default gate would auto-pass it


def test_a_review_with_its_own_gate_does_not_replace_the_reports_gate() -> None:
    original = GateConfig()
    report = _report(rows=[_row("a", 1, passed=True), _row("b", 2, passed=True)], gate=original).model_copy(
        update={"gate": original}
    )
    strict = GateConfig(auto_pass=0.95)
    updated = apply_hitl(report, HitlRequest(updates=[HitlImageUpdate(image_id="a")], gate=strict))
    assert updated.gate == original  # "b" was never judged under the strict gate
    assert updated.images[0].passed is None  # but the batch itself used it


def test_a_batch_gate_does_not_re_roll_the_runs_verdict() -> None:
    # 1 of 2 groups passes: the run passes at run_pass_rate 0.5, fails at 0.9. The stored verdict must be the one
    # the stored gate gives, or the next batch without a gate silently flips it.
    original = GateConfig(run_pass_rate=0.5)
    report = _report(rows=[_row("a", 1, passed=True), _row("b", 2, passed=False)], gate=original).model_copy(
        update={"gate": original}
    )
    strict_batch = apply_hitl(
        report, HitlRequest(updates=[HitlImageUpdate(image_id="a", hitl_rating=5)], gate=GateConfig(run_pass_rate=0.9))
    )
    assert strict_batch.gate == original
    assert strict_batch.verdict.passed is True
    expected = summarise(strict_batch.images, gate=original, n_images=2)
    assert (strict_batch.aggregate, strict_batch.verdict) == expected


def test_save_takes_the_run_lock(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from contextlib import contextmanager

    store = ReportStore(tmp_path)
    held: list[str] = []
    real = store._update_lock

    @contextmanager
    def recording(run_id: str):  # noqa: ANN202
        with real(run_id):
            held.append(run_id)
            yield

    monkeypatch.setattr(store, "_update_lock", recording)
    store.save(_report("run-1"))
    assert held == ["run-1"]
    store.review("run-1", HitlRequest())  # review saves under its own lock without re-taking it
    assert held == ["run-1", "run-1"]


def test_a_lock_file_stays_under_the_reports_root(tmp_path) -> None:
    store = ReportStore(tmp_path)
    store.save(_report("run-1"))
    with store._update_lock("run-1"):
        assert (tmp_path / ".run-1.lock").is_file()
    with pytest.raises(ProofError, match="invalid run_id"), store._update_lock("../outside"):
        pass
    assert not (tmp_path.parent / ".outside.lock").exists()
    assert not (tmp_path.parent / "..outside.lock").exists()


def test_a_lock_symlink_out_of_the_reports_root_is_refused(tmp_path) -> None:
    """open() follows a lock-file symlink, so a link out of the reports root must be refused before that."""
    reports = tmp_path / "reports"
    reports.mkdir()
    outside = tmp_path / "outside.lock"
    outside.write_text("keep-me", encoding="utf-8")
    os.symlink(outside, reports / ".run-1.lock")
    store = ReportStore(reports)
    with pytest.raises(ProofError, match="invalid run_id"):
        store.save(_report("run-1"))
    assert outside.read_text(encoding="utf-8") == "keep-me"


def test_unknown_run_ids_create_no_lock_files(tmp_path) -> None:
    store = ReportStore(tmp_path)
    assert store.delete("never-stored") is False
    with pytest.raises(FileNotFoundError):
        store.review("never-stored", HitlRequest())
    assert not list(tmp_path.glob(".*.lock"))


def test_a_failed_save_keeps_the_stored_report_and_leaves_no_temp_file(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import os

    store = ReportStore(tmp_path)
    path = store.save(_report())
    before = path.read_bytes()
    assert path.stat().st_mode & 0o777 == 0o600

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        store.save(_report(rows=[_row("other", 9)]))
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*.tmp"))
