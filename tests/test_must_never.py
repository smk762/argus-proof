"""Guards for rules in INVARIANTS.md (and CLAUDE.md's "Must never happen (gaps)") that no other test covers (#81)."""

from __future__ import annotations

import ast
import posixpath
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from dockerfile_parser import Instruction, Stage, instructions, stages

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "argus_proof"

# AGPL-3.0 packages: importing one in-process puts proof under the AGPL. NudeNet is reached over HTTP through
# argus_cortex.moderation.NudeNetClient. argus-ci's `agpl-import` suite rule catches the same thing fleet-wide.
AGPL = {"nudenet", "ultralytics"}

# Optional-extra dependencies that must stay lazy: importing any proof module must not load them, so the core install
# works without them and each adapter reports is_available() instead of failing at import.
HEAVY = (
    "torch",
    "diffusers",
    "transformers",
    "accelerate",
    "insightface",
    "onnxruntime",
    "pyiqa",
    "torchmetrics",
    "ImageReward",
    "fiftyone",
    "umap",
    "optuna",
    "polars",
    "krippendorff",
    "PIL",
    "imagehash",
)

# Model weights (Llama Guard, NudeNet, checkpoints) are never committed or shipped: they are fetched at run time
# under their own licences.
WEIGHT_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".gguf", ".h5", ".pb", ".tflite")


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "__import__")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            )
        ):
            roots.add(node.args[0].value.split(".")[0])
    return roots


def test_no_agpl_package_is_imported_in_process() -> None:
    offenders = {
        str(path.relative_to(ROOT)): sorted(_imported_roots(ast.parse(path.read_text(encoding="utf-8"))) & AGPL)
        for path in SRC.rglob("*.py")
    }
    assert {k: v for k, v in offenders.items() if v} == {}


def test_argus_puppet_is_reached_over_http_only() -> None:
    # Proof speaks puppet's wire (scoring/scorers/pose.py): the package would bring its own argus-cortex pin and
    # onnxruntime, and its weights belong in its service.
    importers = [
        str(path.relative_to(ROOT))
        for path in [*SRC.rglob("*.py"), *(ROOT / "tests").rglob("*.py")]
        if "argus_puppet" in _imported_roots(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert importers == []
    assert "argus-puppet" not in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def _requirement_name(requirement: str) -> str | None:
    """The distribution name of a PEP 508 requirement, normalised the way pip compares names (PEP 503)."""
    token = requirement.split(";", 1)[0].strip()
    token = re.split(r"\s+", token, maxsplit=1)[0]
    token = token.split("[", 1)[0]
    token = re.split(r"[<>=!~]", token, maxsplit=1)[0].strip().strip("'\"")
    if not token:
        return None
    return re.sub(r"[-_.]+", "-", token).lower()


def _pyproject_dependency_names(pyproject: Path) -> set[str]:
    """Dependency names from project tables, dependency-groups and uv sources."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    raw: list[str] = []
    project = data.get("project") or {}
    raw.extend(spec for spec in project.get("dependencies") or [] if isinstance(spec, str))
    for group in (project.get("optional-dependencies") or {}).values():
        raw.extend(spec for spec in group if isinstance(spec, str))
    for group in (data.get("dependency-groups") or {}).values():
        if isinstance(group, list):
            raw.extend(spec for spec in group if isinstance(spec, str))
    sources = ((data.get("tool") or {}).get("uv") or {}).get("sources") or {}
    if isinstance(sources, dict):
        raw.extend(name for name in sources if isinstance(name, str))
    return {name for spec in raw if (name := _requirement_name(spec))}


def test_argus_echo_is_reached_over_http_only() -> None:
    # Proof speaks echo's wire (backends/echo.py): the package pins an argus-cortex proof can't share, and its engines
    # belong in their own images. PEP 503 folds argus_echo, Argus-Echo and argus.echo into the same name.
    importers = [
        str(path.relative_to(ROOT))
        for path in [*SRC.rglob("*.py"), *(ROOT / "tests").rglob("*.py")]
        if "argus_echo" in _imported_roots(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert importers == []
    assert "argus-echo" not in _pyproject_dependency_names(ROOT / "pyproject.toml")


def test_echo_dependency_spellings_normalise_to_one_name(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "\n".join(
            [
                "[project]",
                'dependencies = ["Argus_Echo >= 1"]',
                "",
                "[project.optional-dependencies]",
                'extra = ["argus.echo[cpu]"]',
                "",
                "[dependency-groups]",
                'dev = ["argus-echo"]',
                "",
                "[tool.uv.sources]",
                'argus_echo = { path = "../argus-echo" }',
                "",
            ]
        ),
        encoding="utf-8",
    )
    assert _pyproject_dependency_names(pyproject) == {"argus-echo"}


def test_the_import_scan_sees_every_form() -> None:
    tree = ast.parse(
        "import nudenet\nfrom ultralytics.models import YOLO\nimportlib.import_module('dyn.x')\n__import__('a')"
    )
    # One distinct root per form, so losing any one form (the dynamic import above all) fails here.
    assert _imported_roots(tree) == {"nudenet", "ultralytics", "dyn", "a"}


def test_importing_every_module_loads_no_heavy_dependency() -> None:
    # A fresh interpreter, so modules other tests imported don't count.
    script = (
        "import importlib, pkgutil, sys, argus_proof\n"
        "for m in pkgutil.walk_packages(argus_proof.__path__, 'argus_proof.'):\n"
        "    importlib.import_module(m.name)\n"
        f"print(','.join(h for h in {HEAVY!r} if h in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=120)
    assert out.stdout.strip() == "", f"imported at module load: {out.stdout.strip()}"


def test_no_model_weights_are_committed() -> None:
    # -z: raw NUL-separated paths. Without it git quotes and C-escapes a name with
    # non-ASCII or special characters ("caf\303\251.safetensors"), hiding its suffix.
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30
    ).stdout.split("\0")

    assert [p for p in tracked if p.lower().endswith(WEIGHT_SUFFIXES)] == []


def test_the_image_fetches_no_model_weights() -> None:
    # Llama Guard's licence restricts redistributing its weights, and proof's MIT image must not carry AGPL ones
    # (NudeNet's live in argus-retina's image): the image ships code only, and a host fetches weights itself. These
    # are the ways a Dockerfile would pull them in.
    assert _weight_fetches((ROOT / "Dockerfile").read_text(encoding="utf-8")) == []

    # The Dockerfile's text is not the whole image (audit pack-argus-proof-bd5ce3f207). A script copied from the build
    # context and run, or a base image that bakes weights in, would pass the scan above. So the final stage takes
    # nothing from the context, only the build stage's wheel (built from src/, where no weight file is committed:
    # test_no_model_weights_are_committed), and every base image is one of the known code-only ones. That also keeps
    # .git and its history out of the image (audit pack-argus-proof-5dd411b654). Still unchecked: a pip dependency
    # that downloads weights while it installs.
    assert _runtime_stage_problems((ROOT / "Dockerfile").read_text(encoding="utf-8")) == []
    # ...but it still ships the GPU tenant manifest where argus-cortex looks for it (the working directory, /app).
    assert "/app/gpu-tenant.yaml" in _copied_to(_dockerfile_stages()[-1]), "the final stage copies no gpu-tenant.yaml"


def _copy_source_name(src: str) -> str:
    """The name a directory COPY/ADD destination takes from *src*.

    ``.`` and ``..`` are directories, not filenames. Joining the basename ``..`` onto the destination
    walks out of it (``/app/..`` → ``/``); the copy's contents land in the destination itself.
    """
    name = posixpath.basename(src.rstrip("/"))
    return "." if name in (".", "..") else name


def _copied_to(stage: Stage) -> set[str]:
    """Where the stage's COPY/ADD instructions put files: a relative destination is under that instruction's WORKDIR,
    and a destination that is a directory (a trailing ``/``, ``.``, the WORKDIR itself, or several sources) takes
    each source's basename (audit pack-argus-proof-d94a5074a9). A ``.`` or ``..`` source does not change that
    destination (audit pack-argus-proof-9a7a4f4ca5)."""
    landed: set[str] = set()
    for ins in stage.instructions:
        if ins.keyword not in ("COPY", "ADD") or len(ins.operands) < 2:
            continue
        *sources, dest = ins.operands
        target = ins.expand(dest)
        if target is None:
            # An unresolved destination is not "copied nowhere": the check cannot see where it landed
            # (audit pack-argus-proof-9079e9a480).
            raise ValueError(f"COPY/ADD destination {dest!r} could not be expanded: {ins}")
        resolved = posixpath.normpath(posixpath.join(ins.workdir, target))
        is_dir = target.endswith("/") or target in (".", "./") or resolved == ins.workdir or len(sources) > 1
        if is_dir:
            for src in sources:
                # Docker copies a directory's contents into the destination, not the directory under its own name
                # (audit pack-argus-proof-2e69897a82). A file source still lands as dest/basename.
                if _copy_source_is_dir(src):
                    landed.add(resolved)
                else:
                    landed.add(posixpath.normpath(posixpath.join(resolved, _copy_source_name(src))))
        else:
            landed.add(resolved)
    return landed


def _copy_source_is_dir(src: str) -> bool:
    """Whether COPY/ADD treats *src* as a directory: a trailing slash, ``.`` / ``..``, or a directory in the tree."""
    trimmed = src.rstrip("/")
    if src.endswith("/") or trimmed in {".", "..", ""} or src in {".", "./"}:
        return True
    return (ROOT / trimmed).is_dir()


def test_the_manifest_is_found_however_its_copy_is_spelled() -> None:
    head = "FROM python:3.11-slim AS build\nFROM python:3.11-slim\nWORKDIR /app\n"
    for copy in (
        "COPY --from=build /src/gpu-tenant.yaml /app/gpu-tenant.yaml\n",
        "COPY --from=build /src/gpu-tenant.yaml /app/\n",
        "COPY --from=build /src/gpu-tenant.yaml .\n",
        "COPY --from=build /src/gpu-tenant.yaml gpu-tenant.yaml\n",
        "COPY\t--from=build /src/gpu-tenant.yaml /app\n",
        "  copy --from=build \\\n    /src/gpu-tenant.yaml ./\n",
    ):
        assert "/app/gpu-tenant.yaml" in _copied_to(stages(head + copy)[-1]), copy
    for copy in (
        "COPY --from=build /src/gpu-tenant.yaml /etc/\n",
        "COPY --from=build /src/gpu-tenant.yaml /app/x.yaml\n",
    ):
        assert "/app/gpu-tenant.yaml" not in _copied_to(stages(head + copy)[-1]), copy


def test_copied_to_normalizes_dot_and_dotdot_sources() -> None:
    head = "FROM python:3.11-slim\nWORKDIR /app\n"
    assert _copied_to(stages(head + "COPY . /app\n")[-1]) == {"/app"}
    assert _copied_to(stages(head + "COPY ./ /app/\n")[-1]) == {"/app"}
    assert _copied_to(stages(head + "COPY src/. /app\n")[-1]) == {"/app"}
    # Destination `/app/` normalizes to `/app`. `..` is a directory source, so it must not walk that
    # destination up to `/` (audit pack-argus-proof-9a7a4f4ca5).
    assert _copied_to(stages(head + "COPY .. /app/\n")[-1]) == {"/app"}
    assert _copied_to(stages(head + "COPY src/.. /app/\n")[-1]) == {"/app"}
    # `..` elsewhere in the source is normalized to the real basename; it does not change the destination.
    assert _copied_to(stages(head + "COPY src/../gpu-tenant.yaml /app/\n")[-1]) == {"/app/gpu-tenant.yaml"}
    # A directory source copies its contents into the destination, not the directory under its own name.
    assert _copied_to(stages(head + "COPY config/ /app/\n")[-1]) == {"/app"}
    assert _copied_to(stages(head + "COPY tests/ /app/\n")[-1]) == {"/app"}


# Every image a stage may start FROM, by repository (tag and digest stripped): code only.
CODE_ONLY_IMAGES = {"python"}
# External images the runtime stage may take files from, and exactly which files (audit pack-argus-proof-c3c83925ae).
EXTERNAL_COPY_SOURCES = {"ghcr.io/astral-sh/uv": {"/uv", "/uvx"}}
# What the runtime stage may take from the build stage: the tenant manifest, and the wheels it installs through a
# bind mount. Not a directory such as /src, which holds the whole build context (audit pack-argus-proof-4e7bcbc892).
BUILD_STAGE_SOURCES = {"/src/gpu-tenant.yaml", "/dist"}


def _repository(image: str) -> str:
    """``ghcr.io/astral-sh/uv:0.13.5@sha256:…`` → ``ghcr.io/astral-sh/uv``; ``python:3.11-slim`` → ``python``."""
    image = image.split("@", 1)[0]
    head, _, last = image.rpartition("/")
    return f"{head}/{last.split(':', 1)[0]}" if head else last.split(":", 1)[0]


def _dockerfile_stages(text: str | None = None) -> list[Stage]:
    """The Dockerfile's stages as BuildKit reads them (tests/dockerfile_parser.py): continuations joined, comment
    lines dropped even inside a continuation (audit pack-argus-proof-97bed1a07b), the keyword split from its arguments
    on any whitespace (pack-argus-proof-8bbb8e4582), ``FROM`` flags (``--platform=…``) skipped
    (pack-argus-proof-51ebaf2dc3) and build args expanded."""
    return stages((ROOT / "Dockerfile").read_text(encoding="utf-8") if text is None else text)


def _runtime_stage_problems(text: str) -> list[str]:
    """Why the runtime (last) stage could carry something other than code, or [] if it can't.

    Every base image is a code-only one. The runtime stage takes nothing from the build context: each COPY/ADD, each
    bind mount and each mount seeded ``from=`` a stage or an image (a cache mount too: pack-argus-proof-96f45bb84a)
    names a source with ``--from=`` / ``from=``, that source is an earlier stage of this file or an allowed external
    image, and the paths it takes are the allowed ones. A source or base that names a build arg with no default can't
    be checked, so it is a problem."""
    parsed = _dockerfile_stages(text)
    problems = [
        f"base image {s.raw_base!r} is not code-only"
        for s in parsed
        if s.base is None or _repository(s.base) not in CODE_ONLY_IMAGES
    ]
    earlier = {s.alias.lower() for s in parsed[:-1] if s.alias} | {str(i) for i in range(len(parsed) - 1)}

    def check(kind: str, raw: str | None, paths: list[str], ins: Instruction) -> None:
        source = None if raw is None else ins.expand(raw)
        if raw is None:
            problems.append(f"{kind} from the build context: {ins}")
        elif source is None:
            problems.append(f"{kind} from {raw!r}, a build arg with no default: {ins}")
        elif source.lower() in earlier:
            bad = [p for p in paths if p not in BUILD_STAGE_SOURCES]
            if bad:
                problems.append(
                    f"{kind} takes {bad} from stage {source!r}, not only {sorted(BUILD_STAGE_SOURCES)}: {ins}"
                )
        elif _repository(source) in EXTERNAL_COPY_SOURCES:
            bad = [p for p in paths if p not in EXTERNAL_COPY_SOURCES[_repository(source)]]
            if bad:
                problems.append(f"{kind} takes {bad} from image {source!r}: {ins}")
        else:
            problems.append(f"{kind} from {source!r}, which is neither an earlier stage nor an allowed image: {ins}")

    for ins in parsed[-1].instructions if parsed else []:
        if ins.keyword in ("COPY", "ADD"):
            check(ins.keyword, ins.flag("from"), ins.operands[:-1], ins)
        for mount in ins.mounts:
            kind = mount.get("type") or "bind"
            if kind == "bind" or mount.get("from"):
                check(f"{kind} mount", mount.get("from") or None, [mount.get("source") or mount.get("src") or "/"], ins)
    return problems


def test_the_runtime_stage_check_catches_every_way_in() -> None:
    ok = (
        "FROM --platform=linux/amd64 python:3.11-slim AS build\nRUN make\n"
        "FROM python:3.11-slim\n"
        "COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:abc /uv /uvx /bin/\n"
        "COPY --from=build /src/gpu-tenant.yaml /app/gpu-tenant.yaml\n"
        "RUN --mount=type=bind,from=build,source=/dist,target=/dist pip install /dist/*.whl\n"
    )
    assert _runtime_stage_problems(ok) == []
    assert (_dockerfile_stages(ok)[0].base, _dockerfile_stages(ok)[0].alias) == ("python:3.11-slim", "build")
    assert _runtime_stage_problems(ok + "RUN --mount=type=cache,target=/root/.cache true\n") == []
    for bad in (
        "FROM --platform=linux/amd64 ghcr.io/x/weights:1 AS build\n",  # a --platform flag hid the base image
        "COPY --from=ghcr.io/x/weights:latest /models /app/models\n",  # an external image, not a stage
        "COPY --from=build /src /app\n",  # the whole build context, through the build stage
        "COPY --from=ghcr.io/astral-sh/uv:0.13.5 /models /models\n",  # an allowed image, a path it isn't allowed
        "RUN --mount=type=bind,from=someimage,source=/models,target=/m cp -r /m /models\n",
        "RUN --mount=type=bind,source=/,target=/ctx cp -r /ctx /app\n",  # the build context
        "COPY weights.bin /app/\n",
        # A cache mount seeded from an image, or from a stage path that isn't allowed (pack-argus-proof-96f45bb84a).
        "RUN --mount=type=cache,from=ghcr.io/x/weights:1,source=/models,target=/x cp -r /x /app\n",
        "RUN --mount=type=cache,from=build,source=/src,target=/x cp -r /x /app\n",
        # A tab after FROM no longer merges this stage into the previous one (pack-argus-proof-8bbb8e4582).
        "FROM\tpython:3.11-slim\nCOPY weights.bin /app/\n",
        "FROM\tghcr.io/x/weights:1\n",
        # A comment line inside a continuation no longer splits the COPY in two (pack-argus-proof-97bed1a07b).
        "COPY \\\n# the weights\n  weights.bin /app/\n",
        # A build arg with no default: the build could name any image.
        "ARG W\nCOPY --from=$W /models /app/models\n",
    ):
        assert _runtime_stage_problems(ok + bad) != [], bad


def _weight_fetches(text: str) -> list[str]:
    """The banned names a Dockerfile spells, in its raw text or in its instructions as Docker runs them: continuation
    lines joined (``hf \\`` then ``download``), whitespace runs collapsed and shell quotes dropped (``"hug""gingface"``)
    (audit pack-argus-proof-98467e4c68). A backslash before any other character is a shell escape (``hug\\gingface``,
    ``hf\\ download``), and ``${}`` is removed so it cannot split a banned name (pack-argus-proof-5fb9039cff).
    ``$IFS`` / ``${IFS}`` is read both ways: as the whitespace the shell makes of it (``hf${IFS}download`` is
    ``hf download``) and as nothing (``hug${IFS}gingface``) (pack-argus-proof-de4f28ccc3, pack-argus-proof-1a242923cd)."""
    banned = ("huggingface", "hf_hub", "snapshot_download", "hf download", "llama", "nudenet", *WEIGHT_SUFFIXES)
    joined = " ".join(str(ins) for ins in instructions(text))
    unescaped = re.sub(r"\\(.)", r"\1", joined).replace("${}", "")
    ifs = re.compile(r"\$(?:\{IFS[^}]*\}|IFS(?!\w))")
    normalised = [
        re.sub(r"\s+", " ", re.sub(r"[\"']", "", ifs.sub(spelling, unescaped))).lower() for spelling in (" ", "")
    ]
    return [b for b in banned if b in text.lower() or any(b in n for n in normalised)]


def test_a_split_or_quoted_weight_fetch_is_caught() -> None:
    for text in (
        "FROM python:3.11-slim\nRUN hf \\\n    download meta/x\n",
        "FROM python:3.11-slim\r\nRUN hf \\\r\n download meta/x\r\n",
        'FROM python:3.11-slim\nRUN pip install "hug""gingface_hub"\n',
        "FROM python:3.11-slim\nRUN python -c 'import hf_''hub'\n",
        "FROM python:3.11-slim\nRUN hug\\gingface\n",
        "FROM python:3.11-slim\nRUN hf\\ download meta/x\n",
        "FROM python:3.11-slim\nRUN hug${IFS}gingface\n",
        "FROM python:3.11-slim\nRUN hf${IFS}download meta/x\n",
        "FROM python:3.11-slim\nRUN hf$IFS'download' meta/x\n",
        "FROM python:3.11-slim\nRUN hug\\\ngingface\n",  # BuildKit joins a continuation with no space
        "FROM python:3.11-slim\nRUN hf \\\n# a comment\n  download meta/x\n",
        "FROM python:3.11-slim\nRUN $'huggingface'\n",
    ):
        assert _weight_fetches(text) != [], text
    assert _weight_fetches("FROM python:3.11-slim\nRUN pip install pillow\n") == []


# useradd's options (shadow-utils), with whether each takes a value. getopt_long also takes a unique prefix of a long one.
# fmt: off
_USERADD_LONG = dict.fromkeys((
    "base-dir", "comment", "home-dir", "expiredate", "inactive", "gid", "groups", "skel", "key", "password", "root",
    "prefix", "shell", "uid", "selinux-user", "selinux-range",
), True) | dict.fromkeys((
    "add-subids-for-system", "btrfs-subvolume-home", "defaults", "help", "no-log-init", "create-home",
    "no-create-home", "no-user-group", "non-unique", "system", "user-group",
), False)
# fmt: on
_USERADD_SHORT_VALUE, _USERADD_SHORT_FLAG = set("bcdefgGkKpPRsuZ"), set("DhlmMNorU")


def _useradd(args: list[str]) -> tuple[str | None, list[str]] | None:
    """``(uid, operands)`` of one useradd invocation, read as its getopt_long does: options and operands in any order
    (``useradd --uid 1000 proof --shell /bin/sh`` creates ``proof``: pack-argus-proof-1987e57c72), ``--uid=1000``,
    ``-u1000`` and clustered short flags (``-mu 1000``) included. ``None`` when an option is unknown or ambiguous,
    which useradd would refuse."""
    uid, operands, i = None, [], 0
    while i < len(args):
        arg, i = args[i], i + 1
        if arg == "--":
            operands += args[i:]
            break
        if arg.startswith("--"):
            name, eq, value = arg[2:].partition("=")
            matches = [o for o in _USERADD_LONG if o == name] or [o for o in _USERADD_LONG if o.startswith(name)]
            if len(matches) != 1:
                return None
            if _USERADD_LONG[matches[0]] and not eq:
                value, i = (args[i] if i < len(args) else ""), i + 1
            if matches[0] == "uid":
                uid = value
        elif arg.startswith("-") and arg != "-":
            for j, c in enumerate(arg[1:], start=2):
                if c in _USERADD_SHORT_VALUE:
                    value = arg[j:]
                    if not value:
                        value, i = (args[i] if i < len(args) else ""), i + 1
                    if c == "u":
                        uid = value
                    break
                if c not in _USERADD_SHORT_FLAG:
                    return None
        else:
            operands.append(arg)
    return uid, operands


def _join_shell_continuations(run: str) -> str:
    """Strip unquoted/double-quoted backslash-newline continuations before splitting on newlines."""
    out: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(run)
    while i < n:
        ch = run[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(ch)
            i += 1
        elif ch == '"' and not in_single:
            in_double = not in_double
            out.append(ch)
            i += 1
        elif ch == "\\" and not in_single:
            if i + 1 < n and run[i + 1] == "\n":
                i += 2
            elif i + 2 < n and run[i + 1] == "\r" and run[i + 2] == "\n":
                i += 3
            else:
                out.append(run[i : i + 2])
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


# ``$'...'`` (ANSI-C quoting) is a quote state of its own in the scanners below: unlike in ``'...'``, a backslash
# escapes, so ``\'`` does not end it (audit pack-argus-proof-0b725df307).
_ANSI_C_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "?": "?"}


def _paren_body(run: str, start: int) -> tuple[str, int]:
    """The text inside a ``$(`` whose body starts at *start*, and the index just after its closing paren."""
    depth, i, n, quote = 1, start, len(run), ""
    while i < n:
        char = run[i]
        if quote == "'":
            quote = "" if char == "'" else quote
            i += 1
            continue
        if char == "\\" and i + 1 < n:
            i += 2
            continue
        if quote == "$'":
            quote = "" if char == "'" else quote
            i += 1
            continue
        if not quote and run.startswith("$'", i):
            quote, i = "$'", i + 2
            continue
        if char == "'" and not quote:
            quote, i = "'", i + 1
            continue
        if char == '"':
            quote, i = ("", i + 1) if quote == '"' else ('"', i + 1)
            continue
        if not quote and char == "(":
            depth += 1
        elif not quote and char == ")":
            depth -= 1
            if depth == 0:
                return run[start:i], i + 1
        i += 1
    raise ValueError(f"unparseable RUN line: {run!r}")


def _command_substitutions(run: str) -> list[str]:
    """Bodies of ``$(...)`` and backticks the shell executes. Single quotes hide them. An unclosed one raises, so a
    guard cannot treat the line as having no commands."""
    bodies: list[str] = []
    i, n, quote = 0, len(run), ""
    while i < n:
        char = run[i]
        if quote == "'":
            quote = "" if char == "'" else quote
            i += 1
            continue
        if char == "\\" and i + 1 < n:
            i += 2
            continue
        if quote == "$'":
            quote = "" if char == "'" else quote
            i += 1
            continue
        if not quote and run.startswith("$'", i):
            quote, i = "$'", i + 2
            continue
        if char == "'" and not quote:
            quote, i = "'", i + 1
            continue
        if char == '"':
            quote, i = ("", i + 1) if quote == '"' else ('"', i + 1)
            continue
        if char == "`":
            end = run.find("`", i + 1)
            if end < 0:
                raise ValueError(f"unparseable RUN line: {run!r}")
            bodies.append(run[i + 1 : end])
            i = end + 1
            continue
        if char == "$" and i + 1 < n and run[i + 1] == "(":
            body, i = _paren_body(run, i + 2)
            bodies.append(body)
            continue
        i += 1
    return bodies


def _strip_shell_comments(text: str) -> str:
    """Drop shell comments (``#`` at the start of a word, outside quotes) and keep the newline that ends them.

    shlex's default commenters eat that newline, so a later command on the next line is glued on or dropped
    (audit pack-argus-proof-80db56a08f). A ``#`` mid-word, as in a URL fragment, is not a comment.
    """
    out: list[str] = []
    i, n, quote = 0, len(text), ""
    while i < n:
        char = text[i]
        if quote == "'":
            out.append(char)
            quote = "" if char == "'" else quote
            i += 1
            continue
        if char == "\\" and i + 1 < n:
            out.append(char)
            out.append(text[i + 1])
            i += 2
            continue
        if quote == "$'":
            out.append(char)
            quote = "" if char == "'" else quote
            i += 1
            continue
        if not quote and text.startswith("$'", i):
            out.append("$'")
            quote, i = "$'", i + 2
            continue
        if char == "'" and not quote:
            quote, i = "'", i + 1
            out.append(char)
            continue
        if char == '"':
            quote, i = ("" if quote == '"' else '"'), i + 1
            out.append(char)
            continue
        at_word_start = i == 0 or text[i - 1] in " \t\r\n;&|()<>"
        if not quote and char == "#" and at_word_start:
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(char)
        i += 1
    return "".join(out)


# Separators only. ``<`` and ``>`` are redirections, not boundaries (pack-argus-proof-75c9091382).
_SHELL_PUNCTUATION = "();<>|&\n"
_SHELL_SEPARATORS = frozenset(";|&\n()")
# A number glued to ``<``/``>`` (``2>/dev/null``) is the fd, not a word. A spaced ``2 >file`` is a word.
_FD_PREFIX = re.compile(r"(?:^|(?<=[\s;|&()]))\d+(?=[<>])")


def _mask_shell_quotes(text: str) -> tuple[str, dict[str, str]]:
    """Replace quoted spans with placeholders so a quoted ``|`` or ``&&`` is not later read as an operator.

    Each placeholder maps to the quote-stripped span, with the double-quote escapes shlex's posix mode keeps
    (``\\\\`` and ``\\"`` only). An unclosed quote raises ``ValueError``, as shlex would. Quotes are masked rather
    than lexing with ``posix=False``, because that mode does not honour quotes that begin mid-word.
    """
    out: list[str] = []
    masked: dict[str, str] = {}
    i, n = 0, len(text)
    while i < n:
        char = text[i]
        if char == "\\" and i + 1 < n:
            out.append(text[i : i + 2])
            i += 2
            continue
        ansi_c = text.startswith("$'", i)
        if char not in "'\"" and not ansi_c:
            out.append(char)
            i += 1
            continue
        quote, j = ("'", i + 2) if ansi_c else (char, i + 1)
        content: list[str] = []
        while j < n and text[j] != quote:
            if ansi_c and text[j] == "\\" and j + 1 < n:
                content.append(_ANSI_C_ESCAPES.get(text[j + 1], "\\" + text[j + 1]))
                j += 2
                continue
            if quote == '"' and text[j] == "\\" and j + 1 < n:
                nxt = text[j + 1]
                content.append(nxt if nxt in '\\"' else "\\" + nxt)
                j += 2
                continue
            content.append(text[j])
            j += 1
        if j >= n:
            raise ValueError("No closing quotation")
        key = f"\ue000{len(masked)}\ue001"
        masked[key] = "".join(content)
        out.append(key)
        i = j + 1
    return "".join(out), masked


def _restore_shell_quotes(token: str, masked: dict[str, str]) -> str:
    return re.sub(r"\ue000\d+\ue001", lambda match: masked[match.group(0)], token)


def _commands(run: str) -> list[list[str]]:
    """The simple commands of a RUN's shell line, split at newlines, ``&&``, ``||``, ``;``, ``|`` and the like,
    quoting honoured (a ``useradd`` inside an ``echo '…'`` is not a command). ``$(...)`` and backticks are commands
    too, including inside double quotes, because the shell runs them (audit pack-argus-proof-f6f343174d). An
    unparseable line raises rather than looking like it ran nothing (audit pack-argus-proof-ef9259fee7). Redirections
    (``>``, ``>>``, ``>&``, ``<&``, a glued ``2>``) are not separators: the operator and its target are dropped, and
    a quoted ``|`` or ``&&`` does not split (audit pack-argus-proof-75c9091382)."""
    text = _join_shell_continuations(run)
    nested = [command for body in _command_substitutions(text) for command in _commands(body)]
    text = _strip_shell_comments(text)
    commands: list[list[str]] = [[]]
    try:
        text, masked = _mask_shell_quotes(text)
        # Drop the fd only once the quotes are masked, so a quoted ``2>file`` stays a word.
        text = _FD_PREFIX.sub("", text)
        lexer = shlex.shlex(text, posix=True, punctuation_chars=_SHELL_PUNCTUATION)
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        lexer.commenters = ""
        pending_redirect = False
        for token in lexer:
            if not token:
                continue
            is_operator = set(token) <= set(_SHELL_PUNCTUATION)
            is_redirect = is_operator and ("<" in token or ">" in token)
            if pending_redirect and not is_operator:
                pending_redirect = False
                continue
            pending_redirect = False
            if is_redirect:
                pending_redirect = True
            elif is_operator and set(token) <= _SHELL_SEPARATORS:
                commands.append([])
            else:
                commands[-1].append(_restore_shell_quotes(token, masked))
    except ValueError as exc:
        raise ValueError(f"unparseable RUN line: {run!r}") from exc
    return [c for c in commands if c] + nested


def _creates_uid_1000(command: list[str], name: str | None) -> bool:
    """Whether *command* is a useradd that creates *name* (or any single user when *name* is None) with uid 1000."""
    at = next((k for k, word in enumerate(command) if posixpath.basename(word) == "useradd"), None)
    parsed = None if at is None else _useradd(command[at + 1 :])
    if parsed is None or not (parsed[0] or "").isdigit() or int(parsed[0] or "") != 1000:
        return False
    return len(parsed[1]) == 1 if name is None else parsed[1] == [name]


def _final_stage_user_problem(text: str) -> str | None:  # nosemgrep: dockerfile-user-copy proof pins uid 1000
    """Why the image would run as root, or None. USER does not carry across FROM, so only the final stage counts
    (audit pack-argus-proof-77a315c79e); a USER separated by a tab counts too (pack-argus-proof-3e3960c5cb); and the
    useradd that creates the user with uid 1000 must be a RUN of that stage, not a comment or another stage
    (pack-argus-proof-dcfd160a4c). The uid and the username come from the same useradd invocation: the username is
    its one operand, and its uid option is 1000 (pack-argus-proof-90b88853f3). The instructions are read as BuildKit
    reads them (tests/dockerfile_parser.py). It stays here, beside argus-ci's shared check_dockerfile_user.py, because
    proof's rule is uid 1000 (INVARIANTS.md) and the shared check takes any non-root uid."""
    parsed = _dockerfile_stages(text)
    final = parsed[-1].instructions if parsed else []
    users = [ins for ins in final if ins.keyword == "USER"]
    if not users:
        return "the final stage sets no USER, so the container runs as root"
    user = users[-1].expand(users[-1].rest.strip().strip("\"'"))
    if user is None:
        return f"the final stage's USER {users[-1].rest} names a build arg with no default"
    name = user.split(":", 1)[0]
    if name in {"root", "0"}:
        return f"the final stage's USER is {user}"
    if name.isdigit() and int(name) != 1000:
        return f"the final stage's USER is {user}, not uid 1000"
    expected_name = None if name.isdigit() else name
    runs = [ins for ins in final if ins.keyword == "RUN"]
    try:
        created = any(_creates_uid_1000(command, expected_name) for ins in runs for command in _commands(ins.command))
    except ValueError as exc:
        return str(exc)
    if not created:
        return f"no RUN in the final stage creates {user} with uid 1000"
    return None


def test_the_image_runs_as_a_non_root_user() -> None:
    # The server takes uploads and drives ComfyUI and the scorers; a process that escapes it must not be root in the
    # container. The final stage's last USER wins, so it must name a non-root user (uid 1000, the suite convention)
    # that the final stage creates.
    assert _final_stage_user_problem((ROOT / "Dockerfile").read_text(encoding="utf-8")) is None


def test_a_root_runtime_user_is_caught_however_it_is_spelled() -> None:
    ok = "FROM python:3.11-slim\nRUN useradd --uid 1000 --gid 1000 proof\nUSER proof\n"
    assert _final_stage_user_problem(ok) is None
    for bad in (
        # USER and useradd only in a discarded builder stage: the runtime stage runs as root.
        "FROM python:3.11-slim AS build\nRUN useradd --uid 1000 app\nUSER app\nFROM python:3.11-slim\nCMD x\n",
        # The user is created in the builder stage only.
        "FROM python:3.11-slim AS build\nRUN useradd --uid 1000 app\nFROM python:3.11-slim\nUSER app\n",
        ok + "USER\troot\n",  # a tab, not a space
        ok + "user 0:0\n",
        "FROM python:3.11-slim\n# RUN useradd --uid 1000 proof\nUSER proof\n",  # a commented-out useradd
        'FROM python:3.11-slim\nLABEL note="useradd --uid 1000 proof"\nUSER proof\n',  # not a RUN
        'FROM python:3.11-slim\nRUN echo "x; useradd --uid 1000 proof"\nUSER proof\n',  # quoted, not run
        # The uid and the name come from different useradd invocations, or the name is an option's value
        # (pack-argus-proof-90b88853f3).
        "FROM python:3.11-slim\nRUN useradd --uid 1001 proof && useradd --uid 1000 other\nUSER proof\n",
        "FROM python:3.11-slim\nRUN useradd --uid 1000 --comment proof\nUSER proof\n",
        "FROM python:3.11-slim\nRUN useradd --uid 1000 --home-dir /x other proof\nUSER proof\n",
        "FROM python:3.11-slim\nRUN useradd -u 10001 proof\nUSER proof\n",
        "FROM python:3.11-slim\nARG WHO\nRUN useradd --uid 1000 proof\nUSER $WHO\n",
    ):
        assert _final_stage_user_problem(bad) is not None, bad
    for good in (
        # A useradd split over continuation lines, CRLF included, still counts.
        "FROM python:3.11-slim\r\nRUN useradd \\\r\n  --uid 1000 proof\r\nUSER proof\r\n",
        "FROM python:3.11-slim\nRUN useradd -u 1000 proof\nUSER proof\n",
        "FROM python:3.11-slim\nRUN useradd -mu1000 proof\nUSER proof\n",
        "FROM python:3.11-slim\nRUN useradd --uid=1000 proof && mkdir /x\nUSER proof\n",
        # getopt_long reorders: options after the login name still apply (pack-argus-proof-1987e57c72).
        "FROM python:3.11-slim\nRUN useradd --uid 1000 proof --shell /bin/sh\nUSER proof\n",
        "FROM python:3.11-slim\nRUN useradd proof --uid 1000\nUSER proof\n",
        "FROM python:3.11-slim\nRUN useradd --home /home/proof --uid 1000 proof\nUSER proof:proof\n",
        "FROM python:3.11-slim\nARG WHO=proof\nRUN useradd --uid 1000 proof\nUSER ${WHO}\n",
    ):
        assert _final_stage_user_problem(good) is None, good


def test_an_escaped_quote_in_ansi_c_quoting_does_not_end_it() -> None:
    # Read as a plain '...', the \\' closed the quote and the rest of the script was tracked inside out: the # in the
    # quotes became a comment that swallowed the command after it (audit pack-argus-proof-0b725df307).
    useradd = ["useradd", "--uid", "1000", "proof"]
    assert _strip_shell_comments("echo $'it\\'s # not' && x # gone") == "echo $'it\\'s # not' && x "
    assert _commands("echo $'it\\'s # not' && useradd --uid 1000 proof") == [["echo", "it's # not"], useradd]
    assert _commands("echo $'it\\'s' # don't\nuseradd --uid 1000 proof") == [["echo", "it's"], useradd]
    assert useradd in _commands("echo $'it\\'s' $(useradd --uid 1000 proof)")
    nested = _commands("echo $(printf $'a\\')' && useradd --uid 1000 proof)")
    assert ["printf", "a')"] in nested and useradd in nested
    # In plain single quotes a backslash is literal, so the quote does end there.
    assert _commands("echo 'it\\' && useradd --uid 1000 proof") == [["echo", "it\\"], useradd]


def test_commands_splits_multiline_run_scripts() -> None:
    assert _commands("apt-get update\nuseradd --uid 1000 proof") == [
        ["apt-get", "update"],
        ["useradd", "--uid", "1000", "proof"],
    ]
    assert _commands('echo "a\nuseradd --uid 1000 proof"\nmkdir /x') == [
        ["echo", "a\nuseradd --uid 1000 proof"],
        ["mkdir", "/x"],
    ]
    assert _commands("useradd \\\n  --uid 1000 proof") == [["useradd", "--uid", "1000", "proof"]]
    # A trailing comment must not eat the newline, or the next command is glued on or dropped.
    assert _commands("apt-get install -y curl # deps\nuseradd --uid 1000 proof") == [
        ["apt-get", "install", "-y", "curl"],
        ["useradd", "--uid", "1000", "proof"],
    ]
    # A mid-word # is not a comment: the rest of the line, including a later command, still counts.
    assert _commands("curl http://x/#frag && useradd --uid 1000 proof") == [
        ["curl", "http://x/#frag"],
        ["useradd", "--uid", "1000", "proof"],
    ]
    assert _commands("sed s#a#b# f && useradd --uid 1000 proof") == [
        ["sed", "s#a#b#", "f"],
        ["useradd", "--uid", "1000", "proof"],
    ]


def test_redirections_are_not_command_separators() -> None:
    # A leading redirect used to start a new command whose word 0 was the target, hiding useradd
    # (pack-argus-proof-75c9091382). The operator and its target are dropped; the command stays one.
    assert _commands(">/dev/null useradd x") == [["useradd", "x"]]
    assert _commands("2>/dev/null useradd x") == [["useradd", "x"]]
    assert _commands("cmd >log arg") == [["cmd", "arg"]]
    assert _commands("cmd >>log 2>&1 arg <in 3<&0") == [["cmd", "arg"]]
    assert _commands("useradd --uid 1000 >/dev/null proof") == [["useradd", "--uid", "1000", "proof"]]
    # A spaced number is an argument, not an fd prefix. A quoted operator is not a separator.
    assert _commands("echo 2 >log") == [["echo", "2"]]
    assert _commands("echo '|' useradd") == [["echo", "|", "useradd"]]
    assert _commands('echo "&&" useradd --uid 1000 proof') == [["echo", "&&", "useradd", "--uid", "1000", "proof"]]
    # Real separators still split, including next to a redirect.
    assert _commands(">/dev/null useradd --uid 1000 proof && mkdir /x") == [
        ["useradd", "--uid", "1000", "proof"],
        ["mkdir", "/x"],
    ]
    assert _commands("true | useradd x || false") == [["true"], ["useradd", "x"], ["false"]]
    assert _commands("a; b & c |& d") == [["a"], ["b"], ["c"], ["d"]]
    # The must-never check reads this RUN. A redirect between useradd and its operand, or a glued fd redirect,
    # must not hide the user the final stage creates.
    created = "FROM python:3.11-slim\nRUN useradd --uid 1000 >/dev/null proof\nUSER proof\n"
    assert _final_stage_user_problem(created) is None
    created_fd = "FROM python:3.11-slim\nRUN useradd 2>/dev/null --uid 1000 proof\nUSER proof\n"
    assert _final_stage_user_problem(created_fd) is None


def test_numeric_user_1000_is_accepted_when_useradd_pins_uid_1000() -> None:
    assert _final_stage_user_problem("FROM python:3.11-slim\nRUN useradd --uid 1000 app\nUSER 1000\n") is None
    assert _final_stage_user_problem("FROM python:3.11-slim\nRUN useradd --uid 1000 app\nUSER 1000:1000\n") is None
    assert _final_stage_user_problem("FROM python:3.11-slim\nRUN useradd --uid 1000 app\nUSER 1001\n") is not None
    assert _final_stage_user_problem("FROM python:3.11-slim\nUSER 1000\n") is not None


def test_an_unparseable_run_line_is_a_failure_not_an_empty_command_list() -> None:
    with pytest.raises(ValueError, match="unparseable"):
        _commands('useradd --uid 1000 proof; echo "')


def test_a_useradd_inside_a_command_substitution_is_seen() -> None:
    for run in (
        'echo "$(useradd --uid 1000 proof)"',
        "echo `useradd --uid 1000 proof`",
        "echo $(useradd --uid 1000 proof)",
    ):
        assert any(_creates_uid_1000(command, "proof") for command in _commands(run)), run
    # Single quotes suppress the substitution, so this echo does not create the user.
    quoted = "echo '$(useradd --uid 1000 proof)'"
    assert not any(_creates_uid_1000(command, "proof") for command in _commands(quoted))


def test_an_unexpanded_copy_destination_is_not_treated_as_copying_nothing() -> None:
    text = "FROM python:3.12-slim\nCOPY secret $NOWHERE\n"
    with pytest.raises(ValueError, match="could not be expanded"):
        _copied_to(stages(text)[-1])


def _missing_citations(text: str) -> list[str]:
    """Every backticked ``module::name`` citation in *text* whose test file or function doesn't exist. Any module or
    function name counts, not only ``test_``-prefixed ones, so a row citing ``invariants::check_x`` is checked too
    (audit pack-argus-proof-23e481f356)."""
    cited = set(re.findall(r"`(\w+)::(\w+)`", text))
    defined: dict[str, set[str]] = {}
    for module in {m for m, _ in cited}:
        path = ROOT / "tests" / f"{module}.py"
        # Any def counts, a method of a test class or an async one included (pack-argus-proof-89bd1b97d9).
        tree = ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else ast.Module(body=[], type_ignores=[])
        defined[module] = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return [f"{module}::{name}" for module, name in sorted(cited) if name not in defined[module]]


def test_every_test_claude_md_cites_exists() -> None:
    # INVARIANTS.md and CLAUDE.md's gap rows name their checks; a renamed or deleted test must not leave a row
    # pointing at nothing, which would read as enforced.
    for doc in ("INVARIANTS.md", "CLAUDE.md"):
        assert re.search(r"`\w+::\w+`", (ROOT / doc).read_text(encoding="utf-8")), f"{doc} cites no tests"
    text = "\n".join((ROOT / doc).read_text(encoding="utf-8") for doc in ("INVARIANTS.md", "CLAUDE.md"))
    assert _missing_citations(text) == []


def test_a_citation_without_a_test_prefix_is_still_checked() -> None:
    assert _missing_citations("`invariants::check_x` `test_must_never::helper_y`") == [
        "invariants::check_x",
        "test_must_never::helper_y",
    ]
    assert _missing_citations("`test_must_never::_missing_citations`") == []


def test_a_cited_method_or_async_test_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "class TestA:\n    def test_m(self):\n        pass\n\n    async def test_n(self):\n        pass\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    assert _missing_citations("`test_x::test_m` `test_x::test_n` `test_x::test_gone`") == ["test_x::test_gone"]
