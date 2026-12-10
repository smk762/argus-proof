"""CHANGELOG.md's link references follow its version headings (Keep a Changelog)."""

from __future__ import annotations

import re
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"


def _link_problems(text: str) -> list[str]:
    """Every ``## [x]`` heading has a link definition, and ``[Unreleased]`` compares from the newest release."""
    headings = re.findall(r"^## \[([^\]]+)\]", text, re.MULTILINE)
    links = dict(re.findall(r"^\[([^\]]+)\]: (\S+)$", text, re.MULTILINE))
    problems = [f"no link definition for [{h}]" for h in headings if h not in links]
    releases = [h for h in headings if h != "Unreleased"]
    if "Unreleased" in links and releases and f"/compare/v{releases[0]}...HEAD" not in links["Unreleased"]:
        problems.append(f"[Unreleased] does not compare from v{releases[0]}: {links['Unreleased']}")
    return problems


def test_every_version_heading_links_and_unreleased_starts_at_the_newest_release() -> None:
    # A stale [Unreleased] base shows earlier releases' commits as unreleased (audit pack-argus-proof-36a24fd183,
    # pack-argus-proof-3e222621eb).
    assert _link_problems(CHANGELOG.read_text(encoding="utf-8")) == []


def test_a_stale_unreleased_link_or_a_missing_definition_is_caught() -> None:
    text = (
        "## [Unreleased]\n\n## [0.2.0] - x\n\n## [0.1.0] - x\n\n"
        "[Unreleased]: https://github.com/o/r/compare/v0.1.0...HEAD\n"
        "[0.1.0]: https://github.com/o/r/releases/tag/v0.1.0\n"
    )
    assert _link_problems(text) == [
        "no link definition for [0.2.0]",
        "[Unreleased] does not compare from v0.2.0: https://github.com/o/r/compare/v0.1.0...HEAD",
    ]
