"""Guards for rules in INVARIANTS.md (and CLAUDE.md's "Must never happen (gaps)") that no other test covers (#81)."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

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
    final = _dockerfile_stages()[-1][2]
    assert any(line.upper().startswith("COPY ") and line.split()[-1] == "/app/gpu-tenant.yaml" for line in final), final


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


def _dockerfile_stages(text: str | None = None) -> list[tuple[str, str | None, list[str]]]:
    """``(base image, alias, instructions)`` per stage, with continuation lines joined and comments dropped.

    ``FROM`` flags (``--platform=…``) are skipped, so the base is the image, not the flag
    (audit pack-argus-proof-51ebaf2dc3)."""
    if text is None:
        text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    joined = re.sub(r"\\\r?\n", " ", text)
    stages: list[tuple[str, str | None, list[str]]] = []
    for line in (raw.strip() for raw in joined.splitlines()):
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("FROM "):
            words = [w for w in line.split()[1:] if not w.startswith("--")]
            alias = words[2] if len(words) >= 3 and words[1].upper() == "AS" else None
            stages.append((words[0], alias, []))
        elif stages:
            stages[-1][2].append(line)
    return stages


def _runtime_stage_problems(text: str) -> list[str]:
    """Why the runtime (last) stage could carry something other than code, or [] if it can't.

    Every base image is a code-only one. The runtime stage takes nothing from the build context: each COPY/ADD and
    each bind mount names a source with ``--from=`` / ``from=``, that source is an earlier stage of this file or an
    allowed external image, and the paths it takes are the allowed ones."""
    stages = _dockerfile_stages(text)
    problems = [
        f"base image {base!r} is not code-only" for base, _, _ in stages if _repository(base) not in CODE_ONLY_IMAGES
    ]
    earlier = {alias.lower(): base for base, alias, _ in stages[:-1] if alias}
    earlier.update({str(i): base for i, (base, _, _) in enumerate(stages[:-1])})

    def check(kind: str, source: str | None, paths: list[str], line: str) -> None:
        if source is None:
            problems.append(f"{kind} from the build context: {line}")
        elif source.lower() in earlier:
            bad = [p for p in paths if p not in BUILD_STAGE_SOURCES]
            if bad:
                problems.append(
                    f"{kind} takes {bad} from stage {source!r}, not only {sorted(BUILD_STAGE_SOURCES)}: {line}"
                )
        elif _repository(source) in EXTERNAL_COPY_SOURCES:
            bad = [p for p in paths if p not in EXTERNAL_COPY_SOURCES[_repository(source)]]
            if bad:
                problems.append(f"{kind} takes {bad} from image {source!r}: {line}")
        else:
            problems.append(f"{kind} from {source!r}, which is neither an earlier stage nor an allowed image: {line}")

    for line in stages[-1][2] if stages else []:
        words = line.split()
        if words[0].upper() in ("COPY", "ADD"):
            flags = {k.lower(): v for k, _, v in (w[2:].partition("=") for w in words[1:] if w.startswith("--"))}
            args = [w for w in words[1:] if not w.startswith("--")]
            check(words[0].upper(), flags.get("from"), args[:-1], line)
        for mount in re.findall(r"--mount=(\S+)", line):
            opts = dict(o.partition("=")[::2] for o in mount.split(","))
            if opts.get("type", "bind") == "bind":
                check("mount", opts.get("from") or None, [opts.get("source") or opts.get("src") or "/"], line)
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
    assert _dockerfile_stages(ok)[0][:2] == ("python:3.11-slim", "build")
    for bad in (
        "FROM --platform=linux/amd64 ghcr.io/x/weights:1 AS build\n",  # a --platform flag hid the base image
        "COPY --from=ghcr.io/x/weights:latest /models /app/models\n",  # an external image, not a stage
        "COPY --from=build /src /app\n",  # the whole build context, through the build stage
        "COPY --from=ghcr.io/astral-sh/uv:0.13.5 /models /models\n",  # an allowed image, a path it isn't allowed
        "RUN --mount=type=bind,from=someimage,source=/models,target=/m cp -r /m /models\n",
        "RUN --mount=type=bind,source=/,target=/ctx cp -r /ctx /app\n",  # the build context
        "COPY weights.bin /app/\n",
    ):
        assert _runtime_stage_problems(ok + bad) != [], bad


def _weight_fetches(text: str) -> list[str]:
    """The banned names a Dockerfile spells, in its raw text or in its instructions as Docker runs them: continuation
    lines joined (``hf \\`` then ``download``), whitespace runs collapsed and shell quotes dropped (``"hug""gingface"``)
    (audit pack-argus-proof-98467e4c68). A backslash before any other character is a shell escape (``hug\\gingface``,
    ``hf\\ download``), and ``${IFS}`` / ``${}`` are removed so they cannot split a banned name
    (pack-argus-proof-5fb9039cff)."""
    banned = ("huggingface", "hf_hub", "snapshot_download", "hf download", "llama", "nudenet", *WEIGHT_SUFFIXES)
    instructions = " ".join(line for _, _, lines in _dockerfile_stages(text) for line in lines)
    unescaped = re.sub(r"\\(.)", r"\1", instructions)
    deobf = re.sub(r"\$\{(?:IFS)?\}", "", unescaped)
    normalised = re.sub(r"\s+", " ", re.sub(r"[\"']", "", deobf)).lower()
    return [b for b in banned if b in text.lower() or b in normalised]


def test_a_split_or_quoted_weight_fetch_is_caught() -> None:
    for text in (
        "FROM python:3.11-slim\nRUN hf \\\n    download meta/x\n",
        "FROM python:3.11-slim\r\nRUN hf \\\r\n download meta/x\r\n",
        'FROM python:3.11-slim\nRUN pip install "hug""gingface_hub"\n',
        "FROM python:3.11-slim\nRUN python -c 'import hf_''hub'\n",
        "FROM python:3.11-slim\nRUN hug\\gingface\n",
        "FROM python:3.11-slim\nRUN hf\\ download meta/x\n",
        "FROM python:3.11-slim\nRUN hug${IFS}gingface\n",
        "FROM python:3.11-slim\nRUN $'huggingface'\n",
    ):
        assert _weight_fetches(text) != [], text
    assert _weight_fetches("FROM python:3.11-slim\nRUN pip install pillow\n") == []


def _final_stage_user_problem(text: str) -> str | None:
    """Why the image would run as root, or None. USER does not carry across FROM, so only the final stage counts
    (audit pack-argus-proof-77a315c79e); a USER separated by a tab counts too (pack-argus-proof-3e3960c5cb); and the
    useradd that creates the user with uid 1000 must be a RUN of that stage, not a comment or another stage
    (pack-argus-proof-dcfd160a4c). The short ``-u 1000`` form counts, and the username has to be that RUN's last
    operand (pack-argus-proof-5b1e25593a). Comments are already dropped and continuations joined (CRLF too)."""
    stages = _dockerfile_stages(text)
    final = stages[-1][2] if stages else []
    users = [m.group(1).strip() for line in final if (m := re.match(r"USER\s+(\S.*)", line, re.IGNORECASE))]
    if not users:
        return "the final stage sets no USER, so the container runs as root"
    user = users[-1]
    if user.split(":", 1)[0] in {"root", "0"}:
        return f"the final stage's USER is {user}"
    name = re.escape(user.split(":", 1)[0])
    runs = [line for line in final if re.match(r"RUN\s", line, re.IGNORECASE)]
    created = re.compile(r"\buseradd\b.*(?:--uid[ =]|-u\s+)1000\b.*\s" + name + r"\s*$")
    # The username is useradd's own last operand. A later command in the same RUN (``&& mkdir``) must not hide it,
    # and a name that only appears earlier in the useradd (``proof --shell /bin/sh``) does not count.
    if not any(created.search(part.strip()) for line in runs for part in re.split(r"\s*(?:&&|;)\s*", line)):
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
        # The username is not the last operand, so this did not create USER proof.
        "FROM python:3.11-slim\nRUN useradd --uid 1000 proof --shell /bin/sh\nUSER proof\n",
    ):
        assert _final_stage_user_problem(bad) is not None, bad
    # A useradd split over continuation lines, CRLF included, still counts.
    split = "FROM python:3.11-slim\r\nRUN useradd \\\r\n  --uid 1000 proof\r\nUSER proof\r\n"
    assert _final_stage_user_problem(split) is None
    short = "FROM python:3.11-slim\nRUN useradd -u 1000 proof\nUSER proof\n"
    assert _final_stage_user_problem(short) is None


def _missing_citations(text: str) -> list[str]:
    """Every backticked ``module::name`` citation in *text* whose test file or function doesn't exist. Any module or
    function name counts, not only ``test_``-prefixed ones, so a row citing ``invariants::check_x`` is checked too
    (audit pack-argus-proof-23e481f356)."""
    cited = set(re.findall(r"`(\w+)::(\w+)`", text))
    return [
        f"{module}::{name}"
        for module, name in sorted(cited)
        if not (path := ROOT / "tests" / f"{module}.py").is_file()
        or not re.search(rf"^(?:async )?def {name}\(", path.read_text(encoding="utf-8"), re.MULTILINE)
    ]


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
