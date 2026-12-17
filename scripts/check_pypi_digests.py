"""Fail when PyPI already holds a file of this release under the same name but with different bytes.

The release workflow uploads with ``skip-existing``, so a re-run of a published tag goes green. That skip compares
file names only: a re-run that rebuilt different bytes (a changed pin, a non-reproducible build) would pass while PyPI
kept the old files, and the GitHub Release and images would ship another artifact than PyPI's. The publish-pypi job
runs this before the upload, so that case fails instead (audit pack-argus-proof-b3db933304).

Usage: ``python3 scripts/check_pypi_digests.py dist`` (the release's name and version come from its wheel's file name).
Standard library only: the publish job has no project environment.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

INDEX = "https://pypi.org/pypi"


def _opener() -> urllib.request.OpenerDirector:
    """An opener that speaks HTTPS only, so neither the URL nor a redirect can reach file:, ftp: or data:."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPRedirectHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


def release_files(name: str, version: str, index: str = INDEX) -> dict[str, str]:
    """``{filename: sha256}`` of what the index holds for this release; empty when it has none yet."""
    url = f"{index}/{urllib.parse.quote(name, safe='')}/{urllib.parse.quote(version, safe='')}/json"
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError(f"refusing a non-https index URL: {url}")
    try:
        with _opener().open(url, timeout=30) as response:
            release = json.load(response)
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return {}
        raise
    return {f["filename"]: f["digests"]["sha256"] for f in release.get("urls", [])}


def mismatches(dist: Path, published: dict[str, str]) -> list[str]:
    """The local files the index already holds under the same name but with a different SHA-256."""
    return [
        path.name
        for path in sorted(dist.iterdir())
        if path.name in published and hashlib.sha256(path.read_bytes()).hexdigest() != published[path.name]
    ]


def main(argv: list[str]) -> int:
    dist = Path(argv[1] if len(argv) > 1 else "dist")
    wheels = sorted(dist.glob("*.whl"))
    if not wheels:
        print(f"::error::no wheel in {dist}", file=sys.stderr)
        return 1
    name, version = wheels[0].name.split("-")[:2]
    bad = mismatches(dist, release_files(name, version))
    for filename in bad:
        print(f"::error::PyPI already has {filename} with different bytes: refusing to skip it as published")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
