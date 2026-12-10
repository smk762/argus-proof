"""Guards on the GitHub Actions workflows that no CI run would otherwise notice."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_every_workflow_sets_a_top_level_permissions_block(path: Path) -> None:
    # Without one, every job (and every called workflow) gets the repository's default GITHUB_TOKEN, which may be
    # read-write (audit pack-argus-proof-970d3e1656, pack-argus-proof-3b2d33183a).
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "permissions" in workflow, f"{path.name} sets no top-level permissions"


def test_a_staging_deploy_runs_only_for_devs_current_tip() -> None:
    # Deploys queue in the order their CI finished: an older dev commit must not deploy after a newer one
    # (audit pack-argus-proof-be4e0a9c0e). The tip check gates the plan step, and every later step needs the plan.
    steps = yaml.safe_load((WORKFLOWS / "pages.yml").read_text(encoding="utf-8"))["jobs"]["deploy"]["steps"]
    fresh = next(s for s in steps if s.get("id") == "fresh")
    assert "workflow_run.head_sha" in str(fresh["env"]) and "branches/dev" in fresh["run"]
    plan = next(i for i, s in enumerate(steps) if s.get("id") == "plan")
    assert plan > steps.index(fresh) and steps[plan]["if"] == "steps.fresh.outputs.stale != 'true'"
    assert all("steps.plan.outputs.go == 'true'" in s.get("if", "") for s in steps[plan + 1 :])
