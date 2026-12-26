"""SHA256 hashing of model files, the identity a RunManifest pins: argus-cortex's, re-exported.

The implementation is :mod:`argus_cortex.hashing` (streamed in 1 MiB chunks; :func:`sha256_cached` memoizes by
resolved path and stat fingerprint for the process). This module stays so existing imports keep working; new code
imports from ``argus_cortex.hashing``.
"""

from __future__ import annotations

from argus_cortex.hashing import sha256_cached, sha256_file

__all__ = ["sha256_cached", "sha256_file"]
