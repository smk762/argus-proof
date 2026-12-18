"""The release and demo-deploy workflows: re-runs that stay idempotent, `latest` that only moves forward, and deploys
that run only for reviewed refs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from workflowharness import condition, load, run_step


def _jobs(name: str) -> dict:
    return load(name)["jobs"]


def _publish_index(job: dict) -> int:
    return next(
        i for i, s in enumerate(job["steps"]) if str(s.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
    )


def test_a_rerun_of_a_published_tag_skips_the_existing_files() -> None:
    # pypa/gh-action-pypi-publish fails on a file the index already has, so a re-run of a published tag went red at
    # TestPyPI and never reached github-release (audit pack-argus-proof-1d835f45f9, pack-argus-proof-368135efb9).
    jobs = _jobs("release.yml")
    for name in ("publish-testpypi", "publish-pypi"):
        steps = jobs[name]["steps"]
        assert steps[_publish_index(jobs[name])].get("with", {}).get("skip-existing") is True, name
    assert jobs["github-release"]["needs"] == "publish-pypi"


def test_pypi_skips_a_file_only_after_checking_its_bytes_match() -> None:
    # skip-existing compares names only: a rebuilt file with other bytes would go green while PyPI kept the old one
    # (audit pack-argus-proof-b3db933304). The digest check runs on the downloaded dist, before the upload.
    steps = _jobs("release.yml")["publish-pypi"]["steps"]
    check = next(i for i, s in enumerate(steps) if s.get("run") == "python3 scripts/check_pypi_digests.py dist")
    download = next(i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("actions/download-artifact@"))
    assert download < check < _publish_index({"steps": steps})


# What `git ls-remote --tags origin 'refs/tags/v*'` lists: an annotated final tag (with its peeled ^{} line), an older
# line's hotfix pushed after it, both spellings of a candidate, and a two-digit minor that must sort after 0.9.
_REFS = """\
1111111111111111111111111111111111111111\trefs/tags/v0.4.1
2222222222222222222222222222222222222222\trefs/tags/v0.4.2
3333333333333333333333333333333333333333\trefs/tags/v0.9.0
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/v0.10.0
bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/v0.10.0^{}
4444444444444444444444444444444444444444\trefs/tags/v0.11.0rc1
5555555555555555555555555555555555555555\trefs/tags/v0.11.0-rc1
"""
_GIT = '[ "$*" = "ls-remote --tags origin refs/tags/v*" ] || exit 1\ncat <<\'EOF\'\n' + _REFS + "EOF"


def _release_tag(tmp_path: Path, event: str, ref_name: str = "") -> dict[str, str]:
    step = next(s for s in _jobs("release.yml")["release-tag"]["steps"] if s.get("id") == "tag")
    env = {"GITHUB_EVENT_NAME": event, "GITHUB_REF_NAME": ref_name, "GITHUB_SHA": "f" * 40, "CORTEX_VERSION": "1.0.0"}
    return run_step(step["run"], tmp_path, env, {"git": _GIT})


@pytest.mark.parametrize(
    ("tag", "latest"),
    [
        ("v0.10.0", "true"),  # the newest final release
        ("v0.4.2", "false"),  # a hotfix of an older line must not move latest backwards
        ("v0.9.0", "false"),  # 0.9 is older than 0.10, not newer
        ("v0.11.0rc1", "false"),  # candidates never move latest, in either spelling
        ("v0.11.0-rc1", "false"),
    ],
)
def test_only_the_newest_final_release_moves_latest(tmp_path: Path, tag: str, latest: str) -> None:
    # A pre-release push moved `latest` (audit pack-argus-proof-6cb2089c8c), and so did an older final tag pushed
    # after a newer one (audit pack-argus-proof-b7a569cb7d).
    assert _release_tag(tmp_path, "push", tag) == {"tag": tag, "sha": "f" * 40, "latest": latest}


def test_a_cortex_dispatch_rebuilds_the_newest_final_release(tmp_path: Path) -> None:
    assert _release_tag(tmp_path, "repository_dispatch") == {"tag": "v0.10.0", "sha": "b" * 40, "latest": "true"}


def test_both_images_move_latest_only_on_the_release_tag_jobs_say_so() -> None:
    jobs = _jobs("release.yml")
    # The push path lists the remote's tags too, so its checkout must not be dispatch-only.
    assert all("if" not in s for s in jobs["release-tag"]["steps"] if str(s.get("uses", "")).startswith("actions/"))
    assert jobs["release-tag"]["outputs"]["latest"] == "${{ steps.tag.outputs.latest }}"
    enable = "enable=${{ needs.release-tag.outputs.latest == 'true' }}"
    for name in ("publish-image", "publish-score-image"):
        meta = next(s for s in jobs[name]["steps"] if s.get("id") == "meta")
        # metadata-action's default latest=auto adds its own `latest` to every final semver tag, which the guard
        # below wouldn't cover.
        assert "latest=false" in meta["with"]["flavor"].split(), name
        latest = [line.strip() for line in meta["with"]["tags"].splitlines() if line.strip().startswith("type=raw")]
        assert latest and all(line.endswith(enable) for line in latest), name


_SAME_REPO = {"full_name": "smk762/argus-proof"}


def _run(conclusion: str = "success", event: str = "push", head: dict = _SAME_REPO) -> dict:
    return {"workflow_run": {"conclusion": conclusion, "event": event, "head_repository": head}}


@pytest.mark.parametrize(
    ("event_name", "ref", "event", "deploys"),
    [
        ("push", "refs/tags/v1.2.3", {}, True),
        # A push of any branch must not deploy, even if the trigger is ever widened (audit pack-argus-proof-6c3b2b7897).
        ("push", "refs/heads/dev", {}, False),
        ("push", "refs/heads/scratch", {}, False),
        ("workflow_dispatch", "refs/heads/dev", {}, True),
        ("workflow_dispatch", "refs/tags/v1.2.3", {}, True),
        ("workflow_dispatch", "refs/heads/scratch", {}, False),
        ("workflow_run", "refs/heads/dev", _run(), True),
        ("workflow_run", "refs/heads/dev", _run(conclusion="failure"), False),
        ("workflow_run", "refs/heads/dev", _run(event="pull_request"), False),
        ("workflow_run", "refs/heads/dev", _run(head={"full_name": "someone/argus-proof"}), False),
        ("pull_request", "refs/pull/1/merge", {}, False),
        ("pull_request_target", "refs/heads/dev", {}, False),
        ("repository_dispatch", "refs/heads/dev", {}, False),
        ("schedule", "refs/heads/dev", {}, False),
    ],
)
def test_the_demo_deploys_only_reviewed_refs(event_name: str, ref: str, event: dict, deploys: bool) -> None:
    # The deploy secrets are in scope once the job runs, so evaluate the whole gate for every event rather than look
    # for its clauses: a dispatch from another branch, a branch push, or a fork's CI run must not deploy (audit
    # pack-argus-proof-46095b1d0c, pack-argus-proof-375f4b35eb, pack-argus-proof-606c089781).
    github = {"event_name": event_name, "ref": ref, "repository": "smk762/argus-proof", "event": event}
    assert condition(_jobs("pages.yml")["deploy"]["if"], github) is deploys


def _exact_ref_step() -> dict:
    steps = _jobs("pages.yml")["deploy"]["steps"]
    assert steps[0]["if"] == "github.event_name != 'workflow_run'"  # first, before any step has the secrets
    return steps[0]


@pytest.mark.parametrize("ref", ["refs/heads/DEV", "refs/heads/Dev", "refs/tags/V1.2.3"])
def test_a_ref_that_matches_dev_or_a_tag_only_ignoring_case_is_refused(tmp_path: Path, ref: str) -> None:
    # GitHub's `==` and startsWith ignore case, so the job's gate lets these through; the exact check must stop them.
    github = {"event_name": "workflow_dispatch", "ref": ref, "repository": "smk762/argus-proof", "event": {}}
    assert condition(_jobs("pages.yml")["deploy"]["if"], github) is True
    with pytest.raises(subprocess.CalledProcessError):
        run_step(_exact_ref_step()["run"], tmp_path, {"GITHUB_REF": ref}, {})


@pytest.mark.parametrize("ref", ["refs/heads/dev", "refs/tags/v1.2.3"])
def test_the_exact_ref_check_lets_dev_and_release_tags_deploy(tmp_path: Path, ref: str) -> None:
    assert run_step(_exact_ref_step()["run"], tmp_path, {"GITHUB_REF": ref}, {}) == {}


def test_condition_rejects_disallowed_syntax_without_backtracking() -> None:
    import time

    t0 = time.perf_counter()
    with pytest.raises(AssertionError):
        condition(" " * 25 + "@", {})
    assert time.perf_counter() - t0 < 0.2
