"""Guards on the GitHub Actions workflows that no CI run would otherwise notice."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml
from workflowharness import WORKFLOWS, condition, load, run_step, workflow_files


def test_string_comparisons_ignore_case_as_github_does() -> None:
    github = {"event_name": "Push", "ref": "refs/heads/Dev", "repository": "smk762/argus-proof", "event": {}}
    assert condition("github.event_name == 'push'", github) is True
    assert condition("github.ref == 'refs/heads/dev'", github) is True
    assert condition("github.ref != 'refs/heads/main'", github) is True


def test_both_workflow_extensions_are_checked(tmp_path: Path) -> None:
    # GitHub runs .yaml workflows too: a guard that globs only *.yml never sees them (audit pack-argus-proof-82f4d94369,
    # pack-argus-proof-f7c85e9a05). And a wrong path must not leave the parametrised guard below with nothing to check.
    for name in ("a.yml", "b.yaml", "notes.md"):
        (tmp_path / name).write_text("", encoding="utf-8")
    assert [p.name for p in workflow_files(tmp_path)] == ["a.yml", "b.yaml"]
    assert workflow_files(WORKFLOWS), f"no workflows found in {WORKFLOWS}"


@pytest.mark.parametrize("path", workflow_files(), ids=lambda p: p.name)
def test_every_workflow_sets_a_read_only_top_level_permissions_block(path: Path) -> None:
    # Without one, every job (and every called workflow) gets the repository's default GITHUB_TOKEN, which may be
    # read-write (audit pack-argus-proof-970d3e1656, pack-argus-proof-3b2d33183a). A block that is there but grants
    # write (`write-all`, or `contents: write` at the top) does the same, so it must be a mapping of read or none
    # scopes; a job that needs a write scope asks for it on the job (audit pack-argus-proof-b914690100,
    # pack-argus-proof-e2c8d49252).
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "permissions" in workflow, f"{path.name} sets no top-level permissions"
    permissions = workflow["permissions"]
    assert isinstance(permissions, dict), f"{path.name}: top-level permissions is {permissions!r}, not a scope mapping"
    granted = {scope: level for scope, level in permissions.items() if level not in ("read", "none")}
    assert not granted, f"{path.name} grants {granted} to every job: grant it on the job that needs it"


_FRESH_ENV = {"GITHUB_REPOSITORY": "smk762/argus-proof", "HEAD_SHA": "c0ffee"}
# Answers only the query the step must make, the dev branch's tip, so asking about anything else fails the step.
_GH_DEV_TIP = (
    'case "$*" in "api repos/smk762/argus-proof/branches/dev --jq .commit.sha") echo {tip} ;; *) exit 1 ;; esac'
)


def _fresh_step() -> dict:
    return next(s for s in load("pages.yml")["jobs"]["deploy"]["steps"] if s.get("id") == "fresh")


@pytest.mark.parametrize(("tip", "stale"), [("c0ffee", None), ("decaf0", "true")], ids=["still-the-tip", "superseded"])
def test_a_staging_deploy_runs_only_for_devs_current_tip(tmp_path: Path, tip: str, stale: str | None) -> None:
    # Deploys queue in the order their CI finished: an older dev commit must not deploy after a newer one
    # (audit pack-argus-proof-be4e0a9c0e). Run the tip check itself, so a step that reads the SHA but never acts on
    # it fails here (audit pack-argus-proof-9dee7a4afd).
    fresh = _fresh_step()
    assert fresh["env"]["HEAD_SHA"] == "${{ github.event.workflow_run.head_sha }}"
    outputs = run_step(fresh["run"], tmp_path, _FRESH_ENV, {"gh": _GH_DEV_TIP.format(tip=tip)})
    assert outputs.get("stale") == stale


def test_a_stale_commit_skips_every_step_after_the_tip_check() -> None:
    steps = load("pages.yml")["jobs"]["deploy"]["steps"]
    fresh = next(i for i, s in enumerate(steps) if s.get("id") == "fresh")
    plan = next(i for i, s in enumerate(steps) if s.get("id") == "plan")
    assert plan > fresh and steps[plan]["if"] == "steps.fresh.outputs.stale != 'true'"
    assert all(s.get("if") == "steps.plan.outputs.go == 'true'" for s in steps[plan + 1 :])


def _web_build_step() -> dict:
    return next(s for s in load("ci.yml")["jobs"]["web"]["steps"] if "npm run build" in s.get("run", ""))


def _pull_request(*, fork: bool, author: str) -> dict:
    return {"event": {"pull_request": {"head": {"repo": {"fork": fork}}, "user": {"login": author}}}}


# Stands in for the build: records that it ran, and whether it was told to go without the deny-list.
_NPM = 'echo "ran=$*" >> "$GITHUB_OUTPUT"; echo "no_denylist=${OPSEC_NO_DENYLIST:-}" >> "$GITHUB_OUTPUT"'


@pytest.mark.parametrize(
    ("github", "withheld"),
    [
        (_pull_request(fork=True, author="someone"), True),
        (_pull_request(fork=False, author="dependabot[bot]"), True),
        (_pull_request(fork=False, author="smk762"), False),
        ({"event_name": "push", "event": {}}, False),
    ],
    ids=["fork", "dependabot", "own-branch", "push"],
)
def test_only_a_forks_or_dependabots_pull_request_builds_without_the_deny_list(
    tmp_path: Path, github: dict, withheld: bool
) -> None:
    # GitHub gives those two no secrets. Any other run with an empty deny-list means the secret is gone, and fails.
    step = _web_build_step()
    assert step["env"]["OPSEC_DENYLIST"] == "${{ secrets.OPSEC_DENYLIST }}"
    no_secrets = condition(step["env"]["NO_SECRETS"].removeprefix("${{").removesuffix("}}").strip(), github)
    assert no_secrets is withheld
    env = {"OPSEC_DENYLIST": "", "NO_SECRETS": str(no_secrets).lower()}
    if withheld:
        assert run_step(step["run"], tmp_path, env, {"npm": _NPM}) == {"ran": "run build", "no_denylist": "1"}
    else:
        with pytest.raises(subprocess.CalledProcessError) as failed:
            run_step(step["run"], tmp_path, env, {"npm": _NPM})
        assert "::error::OPSEC_DENYLIST is empty" in failed.value.stdout
        assert (tmp_path / "github_output").read_text(encoding="utf-8") == ""


def test_a_build_with_the_deny_list_uses_it(tmp_path: Path) -> None:
    env = {"OPSEC_DENYLIST": "a-term", "NO_SECRETS": "false"}
    assert run_step(_web_build_step()["run"], tmp_path, env, {"npm": _NPM}) == {"ran": "run build", "no_denylist": ""}
