"""Every image the Dockerfile copies files out of is pinned by digest, not only by a tag that can be re-pushed."""

from __future__ import annotations

import re
from pathlib import Path

from dockerfile_parser import stages

DOCKERFILE = Path(__file__).resolve().parent.parent / "Dockerfile"
_DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


def _unpinned_copy_sources(text: str) -> list[str]:
    """Every image a ``COPY/ADD --from=`` or a ``RUN --mount=…,from=`` takes files out of with no ``@sha256:`` digest.

    The instructions are read as BuildKit reads them (tests/dockerfile_parser.py), so a flag on a continuation line
    or after a comment line still counts. A source is a build stage only when an earlier ``FROM … AS <name>`` names it
    (or it is an earlier stage's index); any other word is an image, a bare ``alpine`` included. A source that names a
    build arg is read with the defaults in scope, and one with no default is reported as written: the build could make
    it anything (audit packs pack-argus-proof-164940f374, pack-argus-proof-8626e8a7e0)."""
    unpinned: list[str] = []
    parsed = stages(text)
    for i, stage in enumerate(parsed):
        earlier = {s.alias.lower() for s in parsed[:i] if s.alias} | {str(n) for n in range(i)}
        for ins in stage.instructions:
            sources = [ins.flag("from")] if ins.keyword in ("COPY", "ADD") else []
            sources += [m.get("from") for m in ins.mounts]
            for raw in filter(None, sources):
                source = ins.expand(raw)
                if source is not None and source.lower() in earlier:
                    continue
                if source is None or not _DIGEST.search(source):
                    unpinned.append(source or raw)
    return unpinned


def test_images_copied_from_are_pinned_by_digest() -> None:
    # The uv binary runs as root in both stages and sets up the trust store (audit pack-argus-proof-e8bd0b6389).
    assert _unpinned_copy_sources(DOCKERFILE.read_text(encoding="utf-8")) == []


def test_a_tag_only_copy_source_is_caught_and_a_stage_name_is_not() -> None:
    digest = f"@sha256:{'a' * 64}"
    text = (
        "FROM python:3.11-slim AS build\n"
        "FROM python:3.11-slim\n"
        "COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/\n"
        f"COPY --from=ghcr.io/astral-sh/uv:0.13.5{digest} /uv /bin/\n"
        "COPY --chown=1000 --from=build /dist /dist\n"
        "COPY --from=0 /dist /dist\n"
        "RUN --mount=type=bind,from=build,source=/dist,target=/dist true\n"
    )
    assert _unpinned_copy_sources(text) == ["ghcr.io/astral-sh/uv:0.13.5"]


def test_a_source_the_line_layout_hides_is_still_checked() -> None:
    # A continuation before --from (pack-argus-proof-6eacd15d90, pack-argus-proof-25bd63c3d6), a comment line inside
    # the continued instruction, a tab after the keyword, and a cache mount seeded from an image.
    for copy in (
        "COPY \\\n    --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/\n",
        "COPY --chown=1000 \\\n  --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/\n",
        "COPY --chown=1000 \\\r\n  --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/\r\n",
        "COPY --chown=1000 \\\n# a comment\n  --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/\n",
        "COPY\t--from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/\n",
        "RUN --mount=type=cache,from=ghcr.io/x/y:1,target=/x true\n",
    ):
        assert _unpinned_copy_sources("FROM python:3.11-slim\n" + copy) != [], copy


def test_a_build_arg_or_a_bare_image_name_is_not_taken_for_a_stage() -> None:
    digest = f"@sha256:{'a' * 64}"
    for text, expected in (
        # Neither ':' nor '/', but an image all the same (pack-argus-proof-164940f374).
        ("ARG BASE=alpine\nFROM python:3.11-slim\nARG BASE\nCOPY --from=${BASE} /x /x\n", ["alpine"]),
        ("FROM python:3.11-slim\nARG IMAGE=ghcr.io/x/y:1\nCOPY --from=$IMAGE /x /x\n", ["ghcr.io/x/y:1"]),
        # No default: the build arg could name any image (pack-argus-proof-8626e8a7e0).
        ("FROM python:3.11-slim\nARG IMAGE\nCOPY --from=$IMAGE /x /x\n", ["$IMAGE"]),
        # A global ARG the stage does not declare again is not in scope there.
        ("ARG I=build\nFROM python:3.11-slim AS build\nFROM python:3.11-slim\nCOPY --from=$I /x /x\n", ["$I"]),
        ("FROM python:3.11-slim\nCOPY --from=alpine /x /x\n", ["alpine"]),
        # A stage is not an earlier stage of itself.
        ("FROM python:3.11-slim AS build\nCOPY --from=build /x /x\n", ["build"]),
        # Resolved to a digest-pinned image, or to an earlier stage: fine.
        (f"FROM python:3.11-slim\nARG UV=ghcr.io/astral-sh/uv:0.13.5{digest}\nCOPY --from=$UV /uv /bin/\n", []),
        ("FROM python:3.11-slim AS build\nFROM python:3.11-slim\nARG S=build\nCOPY --from=${S} /x /x\n", []),
    ):
        assert _unpinned_copy_sources(text) == expected, text
