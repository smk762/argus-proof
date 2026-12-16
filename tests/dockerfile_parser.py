"""The Dockerfile as BuildKit reads it, for the tests that guard it (test_must_never, test_dockerfile_pins).

The guards used to read the file with regexes over its raw lines, and each one missed a case BuildKit treats as
ordinary: a ``\\``-continued instruction, a comment line inside one, a tab after the keyword, a build arg in a
``--from``. This module reads it once, the same way BuildKit does, so every guard sees the same instructions:

- A line whose last non-blank character is the escape character (``\\``, or the one a ``# escape=`` directive sets)
  continues onto the next one. The pieces are concatenated as written, with no space added (``hug\\`` then
  ``gingface`` is ``huggingface``), on LF and CRLF alike.
- Blank lines and comment lines are dropped, including those inside a continued instruction.
- The keyword is the first word, split on any whitespace, and its case does not matter.
- ``$VAR``, ``${VAR}``, ``${VAR:-word}`` and ``${VAR:+word}`` expand from the ``ARG`` defaults and ``ENV`` values in
  scope: a global ``ARG`` (before the first ``FROM``) for a ``FROM`` line, and inside a stage the ``ARG``s and ``ENV``s
  set before the instruction (a global ``ARG`` only when the stage declares it again). A variable with no value in
  scope does not expand: :meth:`Instruction.expand` returns ``None``, since a build arg could make it anything.

Not read: heredocs (``RUN <<EOF``). Their body lines come through as instructions of their own, which the guards
report rather than pass.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field

_DIRECTIVE = re.compile(r"#\s*([a-zA-Z][a-zA-Z0-9_-]*)\s*=\s*(\S+)\s*$")
_VAR = re.compile(r"\$(?:\{(\w+)(?:(:[-+])([^}]*))?\}|(\w+))")


def expand(value: str, scope: Mapping[str, str | None]) -> str | None:
    """*value* with its variables replaced from *scope*, or ``None`` when one of them has no value there."""
    unresolved = False

    def sub(m: re.Match[str]) -> str:
        nonlocal unresolved
        name = m.group(1) or m.group(4)
        current = scope.get(name)
        if m.group(2) == ":-":
            return current if current else m.group(3)
        if m.group(2) == ":+":
            return m.group(3) if current else ""
        if current is None:
            unresolved = True
            return ""
        return current

    out = _VAR.sub(sub, value)
    return None if unresolved else out


@dataclass(frozen=True)
class Instruction:
    """One instruction, continuations joined. *scope* and *workdir* are what is in effect when it runs."""

    keyword: str
    rest: str
    scope: Mapping[str, str | None] = field(default_factory=dict)
    workdir: str = "/"

    def __str__(self) -> str:
        return f"{self.keyword} {self.rest}"

    @property
    def words(self) -> list[str]:
        return self.rest.split()

    @property
    def flags(self) -> list[tuple[str, str]]:
        """The leading ``--name=value`` flags, names lower-cased, in order (``RUN`` may repeat ``--mount``)."""
        out = []
        for word in self.words:
            if not word.startswith("--"):
                break
            name, _, value = word[2:].partition("=")
            out.append((name.lower(), value))
        return out

    def flag(self, name: str) -> str | None:
        values = [v for n, v in self.flags if n == name]
        return values[-1] if values else None

    @property
    def operands(self) -> list[str]:
        """The words after the leading flags."""
        return self.words[len(self.flags) :]

    @property
    def command(self) -> str:
        """``rest`` without its leading flags, quoting kept: the shell command of a ``RUN``."""
        return re.sub(r"^(?:--\S+\s+)*", "", self.rest)

    @property
    def mounts(self) -> list[dict[str, str]]:
        """Each ``--mount=`` flag's options (``type=bind,from=build,source=/dist`` → a dict)."""
        return [dict(o.partition("=")[::2] for o in v.split(",")) for n, v in self.flags if n == "mount"]

    def expand(self, value: str) -> str | None:
        return expand(value, self.scope)


@dataclass
class Stage:
    """A ``FROM`` and the instructions after it. *base* is the image with its build args expanded (``None`` when one
    has no default); *raw_base* is as written."""

    raw_base: str
    base: str | None
    alias: str | None
    instructions: list[Instruction] = field(default_factory=list)


def _escape_char(text: str) -> str:
    """The escape character: ``\\`` unless a parser directive at the top of the file sets another."""
    for line in text.splitlines():
        m = _DIRECTIVE.match(line.strip())
        if not m:
            break
        if m.group(1).lower() == "escape":
            return m.group(2)
    return "\\"


def instructions(text: str) -> list[Instruction]:
    """Every instruction in *text*, continuations joined and comments dropped, with no scope expanded."""
    continuation = re.compile(re.escape(_escape_char(text)) + r"[ \t]*$")
    logical: list[str] = []
    pending: str | None = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = continuation.search(raw)
        pending = (pending or "") + (raw[: m.start()] if m else raw)
        if not m:
            logical.append(pending)
            pending = None
    if pending is not None:  # a continuation on the last line
        logical.append(pending)
    out = []
    for line in logical:
        parts = line.strip().split(None, 1)
        if parts:
            out.append(Instruction(parts[0].upper(), parts[1].strip() if len(parts) > 1 else ""))
    return out


def _declarations(rest: str, *, env: bool = False) -> list[tuple[str, str | None]]:
    """``ARG A=1 B`` → ``[("A", "1"), ("B", None)]``; ``ENV A=1`` and the old ``ENV A 1`` likewise."""
    try:
        words = shlex.split(rest)
    except ValueError:
        words = rest.split()
    if env and words and "=" not in words[0] and len(words) > 1:  # ENV KEY value with spaces
        return [(words[0], " ".join(words[1:]))]
    return [(name, value if eq else None) for name, eq, value in (w.partition("=") for w in words)]


def stages(text: str) -> list[Stage]:
    """The stages of *text*, each instruction carrying the build args, environment and working directory it sees."""
    global_args: dict[str, str | None] = {}
    out: list[Stage] = []
    scope: dict[str, str | None] = {}
    workdir = "/"
    for ins in instructions(text):
        if ins.keyword == "FROM":
            ops = Instruction("FROM", ins.rest).operands
            raw = ops[0] if ops else ""
            alias = ops[2] if len(ops) >= 3 and ops[1].upper() == "AS" else None
            out.append(Stage(raw, expand(raw, global_args), alias))
            scope, workdir = {}, "/"
            continue
        if not out:
            if ins.keyword == "ARG":
                for name, value in _declarations(ins.rest):
                    global_args[name] = expand(value, global_args) if value is not None else None
            continue
        out[-1].instructions.append(Instruction(ins.keyword, ins.rest, dict(scope), workdir))
        if ins.keyword == "ARG":
            for name, value in _declarations(ins.rest):
                scope[name] = expand(value, scope) if value is not None else global_args.get(name)
        elif ins.keyword == "ENV":
            for name, value in _declarations(ins.rest, env=True):
                scope[name] = expand(value, scope) if value is not None else None
        elif ins.keyword == "WORKDIR":
            target = expand(ins.rest.strip().strip("\"'"), scope) or ""
            workdir = posixpath.normpath(posixpath.join(workdir, target))
    return out
