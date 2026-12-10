"""The release and demo-deploy workflows: re-runs that stay idempotent, and dispatches that deploy only reviewed refs."""

from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def _jobs(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]


def _publish_step(job: dict) -> dict:
    return next(s for s in job["steps"] if str(s.get("uses", "")).startswith("pypa/gh-action-pypi-publish@"))


def test_a_rerun_of_a_published_tag_skips_the_existing_files() -> None:
    # pypa/gh-action-pypi-publish fails on a file the index already has, so a re-run of a published tag went red at
    # TestPyPI and never reached github-release (audit pack-argus-proof-1d835f45f9, pack-argus-proof-368135efb9).
    jobs = _jobs("release.yml")
    for name in ("publish-testpypi", "publish-pypi"):
        assert _publish_step(jobs[name]).get("with", {}).get("skip-existing") is True, name
    assert jobs["github-release"]["needs"] == "publish-pypi"


def test_a_manual_dispatch_deploys_only_dev_or_a_release_tag() -> None:
    # The deploy secrets are in scope once the job runs: a dispatch from any other branch must not build and publish
    # its unreviewed code (audit pack-argus-proof-46095b1d0c, pack-argus-proof-375f4b35eb).
    condition = " ".join(_jobs("pages.yml")["deploy"]["if"].split())
    assert "github.event_name != 'workflow_run'" not in condition
    assert (
        "(github.event_name == 'workflow_dispatch' && "
        "(github.ref == 'refs/heads/dev' || startsWith(github.ref, 'refs/tags/v')))" in condition
    )
