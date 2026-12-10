"""Every image the Dockerfile copies files out of is pinned by digest, not only by a tag that can be re-pushed."""

from __future__ import annotations

import re
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parent.parent / "Dockerfile"


def _unpinned_copy_sources(text: str) -> list[str]:
    """``COPY/ADD --from=<image>`` sources that name an image (a registry path or a tag) with no ``@sha256:`` digest.
    A bare word is a build stage's name and is not checked."""
    sources = re.findall(r"^\s*(?:COPY|ADD)\s+(?:--\S+\s+)*?--from=(\S+)", text, re.MULTILINE | re.IGNORECASE)
    return [s for s in sources if ("/" in s or ":" in s) and not re.search(r"@sha256:[0-9a-f]{64}$", s)]


def test_images_copied_from_are_pinned_by_digest() -> None:
    # The uv binary runs as root in both stages and sets up the trust store (audit pack-argus-proof-e8bd0b6389).
    assert _unpinned_copy_sources(DOCKERFILE.read_text(encoding="utf-8")) == []


def test_a_tag_only_copy_source_is_caught_and_a_stage_name_is_not() -> None:
    text = (
        "FROM python:3.11-slim AS build\n"
        "COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/\n"
        f"COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:{'a' * 64} /uv /bin/\n"
        "COPY --chown=1000 --from=build /dist /dist\n"
    )
    assert _unpinned_copy_sources(text) == ["ghcr.io/astral-sh/uv:0.13.5"]
