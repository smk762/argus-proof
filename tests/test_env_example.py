"""The example env file must not activate a backend URL or a remote key by default."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")


def _active_assignments() -> dict[str, str]:
    assigned: dict[str, str] = {}
    for line in EXAMPLE.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        assigned[name] = value
    return assigned


def test_a1111_base_url_is_commented_so_a_copied_env_does_not_pin_localhost() -> None:
    assert "A1111_BASE_URL" not in _active_assignments()
    assert "# A1111_BASE_URL=" in EXAMPLE


def test_remote_url_and_key_are_commented_so_a_filled_key_cannot_leave_for_the_placeholder() -> None:
    active = _active_assignments()
    assert "ARGUS_PROOF_REMOTE_URL" not in active
    assert "ARGUS_PROOF_REMOTE_API_KEY" not in active
    assert "# ARGUS_PROOF_REMOTE_URL=" in EXAMPLE
    assert "# ARGUS_PROOF_REMOTE_API_KEY=" in EXAMPLE
