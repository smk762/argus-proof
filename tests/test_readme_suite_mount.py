"""The README compose snippet follows the suite-settings directory mount (argus-cortex#209)."""

from __future__ import annotations

from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_compose_snippet_mounts_the_suite_directory() -> None:
    """A compose file that runs proof mounts /etc/argus, not the suite.env file, and joins gid 8120."""
    text = README.read_text(encoding="utf-8")
    assert "/etc/argus:/etc/argus:ro" in text
    assert '      - "8120"' in text
    assert "suite.env:/etc/argus/suite.env" not in text
    assert "${HOME}/.config/argus/suite.env" not in text
