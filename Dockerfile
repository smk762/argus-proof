# syntax=docker/dockerfile:1

# Build stage: only the wheel leaves it. hatch-vcs derives the version from git
# history, so the build context includes .git (keep it out of .dockerignore) and
# this stage needs the git binary (slim ships without it). Neither the source,
# its history nor git reaches the runtime image: anything ever committed and
# later removed stays recoverable from .git, and the runtime user could read it.
# A context with no .git (a `git archive` export) passes VERSION instead.
FROM python:3.13-slim AS build
# Pin past the eMudhra/emSign incident. A floating :latest tag can stay cached
# on a pre-0.13.4 digest, which still trusts emSign ECC Root CA - G3.
# https://discuss.python.org/t/information-for-python-users-regarding-emudhra-emsign-ca-certificate-security-incident/109576
# Pinned by digest as well: a tag can be re-pushed, and this binary runs as root and sets up the trust store.
COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /uvx /bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
# The release tag without its "v". Empty: read the version from .git.
ARG VERSION=""
# Exported for this RUN only, so it neither joins later layers' cache keys nor
# leaks into an environment.
RUN if [ -n "$VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION="$VERSION"; fi \
    && uv build --wheel --out-dir /dist

FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /uvx /bin/

WORKDIR /app

# ComfyUI and the other urllib callers trust this bundle, not certifi.
# Distrust emSign ECC Root CA - G3 and the Comodo AAA cross-sign root.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && sed -i \
        -e 's|^mozilla/emSign_ECC_Root_CA_-_G3|!mozilla/emSign_ECC_Root_CA_-_G3|' \
        -e 's|^mozilla/Comodo_AAA|!mozilla/Comodo_AAA|' \
        /etc/ca-certificates.conf \
    && update-ca-certificates --fresh >/dev/null \
    && rm -rf /var/lib/apt/lists/*

# The GPU tenant manifest, where argus-cortex looks for it (the working directory).
COPY --from=build /src/gpu-tenant.yaml /app/gpu-tenant.yaml

# Extras baked into the image. The default (`latest`, `<version>`) stays light
# and scores phash only. The release also publishes `-score` (`latest-score`,
# `<version>-score`), built with EXTRAS="server,cli,score" ORT_GPU=1 (#99).
ARG EXTRAS="server,cli"
# 1 swaps onnxruntime for onnxruntime-gpu, so InsightFace (identity) runs on CUDA.
# No CUDA base image is needed: PyPI's Linux torch wheels bring the CUDA runtime
# as nvidia-* packages, which onnxruntime-gpu loads too (the identity scorer calls
# onnxruntime.preload_dlls()). torch's are CUDA 13 and onnxruntime-gpu's build is
# CUDA 12: its [cuda,cudnn] extra adds the CUDA 12 libraries it needs beside them
# (curand 10 is the one torch lacks; the sonames differ, so both load), or
# InsightFace silently ran on CPU (#109). scripts/check_scorers.py fails the build's
# smoke test when a library the CUDA provider links is missing. Without a GPU, both
# fall back to CPU.
ARG ORT_GPU=0
# pyiqa (in [score]) depends on opencv-python, the GUI build, whose cv2 needs
# libxcb/libGL that slim lacks. The install below swaps it for the same version of
# opencv-python-headless (same cv2 module, no X11), so `import pyiqa` works here.
# Another [score] dependency already installs the headless build, and both packages
# own cv2/, so uninstalling opencv-python deletes it: the reinstall puts it back.

# pillow + imagehash ride along regardless: they power phash near-dup collapse
# and diversity (honest group pass-rates) at negligible image cost.
# The wheel is bind-mounted from the build stage, so not even it stays in a layer.
RUN --mount=type=bind,from=build,source=/dist,target=/dist \
    python -m pip install --no-cache-dir \
        "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70" \
    && wheel=$(ls /dist/argus_proof-*.whl) \
    && uv pip install --system --no-cache "certifi>=2026.10.19" "argus-proof[${EXTRAS}] @ file://${wheel}" pillow imagehash \
    && if [ "$ORT_GPU" = 1 ]; then \
        uv pip uninstall --system onnxruntime \
        && uv pip install --system --no-cache "onnxruntime-gpu[cuda,cudnn]>=1.21"; \
    fi \
    && cv=$(uv pip show --system opencv-python 2>/dev/null | sed -n 's/^Version: //p') \
    && if [ -n "$cv" ]; then \
        uv pip uninstall --system opencv-python \
        && uv pip install --system --no-cache --reinstall-package opencv-python-headless \
            "opencv-python-headless==$cv"; \
    fi

# Run unprivileged: uid/gid 1000, the suite convention and the usual first host user, so bind-mounted
# runs, reports and model caches stay writable without a chown. The code under /app stays root-owned;
# the user owns only the default runs/ and reports/ dirs (used when ARGUS_PROOF_RUNS_DIR /
# ARGUS_PROOF_REPORTS_DIR are unset) and its home, where the scorers' weight caches live.
RUN groupadd --gid 1000 proof \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/proof --shell /usr/sbin/nologin proof \
    && mkdir -p /app/runs /app/reports /home/proof/.cache \
    && chown proof:proof /app/runs /app/reports \
    && chown -R proof:proof /home/proof
ENV HOME=/home/proof
USER proof

EXPOSE 8104
# serve binds loopback unless told otherwise; the published port needs every interface. Off loopback every write
# route needs ARGUS_PROOF_API_TOKEN as a bearer token and answers 503 until it is set (docs/adr/0019); --cors allows
# only the localhost studio origin.
# On SIGTERM it closes open responses after --graceful-timeout (5 s), then waits up to 300 s for runs in progress
# to store their reports: stop the container with a grace above that (docker stop -t 330, compose
# stop_grace_period: 330s), not Docker's default 10 s, or runs in progress are killed. README "Stopping".
CMD ["argus-proof", "serve", "--host", "0.0.0.0", "--port", "8104", "--cors"]

