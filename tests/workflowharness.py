"""Run pieces of the GitHub Actions workflows in tests: a job's `if:` condition, and a step's `run:` script.

Asserting on a workflow's text only proves the text is there; these evaluate it, so a test can say which events
deploy and what a step writes to `$GITHUB_OUTPUT` (audit pack-argus-proof-9dee7a4afd, pack-argus-proof-606c089781).
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def workflow_files(directory: Path = WORKFLOWS) -> list[Path]:
    """Every workflow GitHub would run: it reads both extensions."""
    return sorted([*directory.glob("*.yml"), *directory.glob("*.yaml")])


def load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


class _NoCase(str):
    """A context string: GitHub's `==` and `!=` ignore case, so `refs/heads/DEV` equals `'refs/heads/dev'` there."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and self.lower() == other.lower()

    def __ne__(self, other: object) -> bool:
        return not self == other

    __hash__ = str.__hash__


class _Context(dict):
    """A GitHub expression context: `a.b.c` lookups, and a missing key reads as empty (as GitHub's null does)."""

    def __getattr__(self, key: str) -> Any:
        value = self.get(key, _Context())
        if isinstance(value, dict):
            return _Context(value)
        return _NoCase(value) if isinstance(value, str) else value


# The subset of the expression language the workflows' conditions use. Anything else fails the test rather than
# being evaluated wrong.
_ALLOWED = re.compile(r"^(?:\s|&&|\|\||==|!=|\(|\)|,|'[^']*'|startsWith|github(?:\.[A-Za-z_][\w-]*)+)*$")


def _eval_node(node: ast.AST, ctx: _Context) -> Any:
    """Evaluate a parsed GitHub `if:` expression AST without ``eval``."""
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(bool(_eval_node(v, ctx)) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(bool(_eval_node(v, ctx)) for v in node.values)
        raise AssertionError(f"unsupported boolean operator: {ast.dump(node.op)}")
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, ctx)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = _eval_node(comparator, ctx)
            if isinstance(op, ast.Eq):
                ok = (
                    left.lower() == right.lower() if isinstance(left, str) and isinstance(right, str) else left == right
                )
            elif isinstance(op, ast.NotEq):
                ok = (
                    left.lower() != right.lower() if isinstance(left, str) and isinstance(right, str) else left != right
                )
            else:
                raise AssertionError(f"unsupported comparison: {ast.dump(op)}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.Call):
        if (
            not (isinstance(node.func, ast.Name) and node.func.id == "startsWith")
            or len(node.args) != 2
            or node.keywords
        ):
            raise AssertionError(f"unsupported call: {ast.dump(node)}")
        s = _eval_node(node.args[0], ctx)
        p = _eval_node(node.args[1], ctx)
        return str(s).lower().startswith(str(p).lower())
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("_"):
            raise AssertionError(f"private attribute access refused: {node.attr}")
        return getattr(_eval_node(node.value, ctx), node.attr)
    if isinstance(node, ast.Name) and node.id == "github":
        return ctx
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    raise AssertionError(f"unsupported expression node: {ast.dump(node)}")


def condition(expression: str, github: dict) -> bool:
    """Evaluate a job's `if:` expression against a `github` context."""
    assert _ALLOWED.match(expression), f"condition uses syntax this harness doesn't evaluate: {expression}"
    # Parenthesised, so the line breaks a folded `>-` block keeps (around more-indented lines) stay inside it.
    python = "(" + expression.replace("&&", " and ").replace("||", " or ") + ")"
    return bool(_eval_node(ast.parse(python, mode="eval").body, _Context(github)))


def run_step(script: str, tmp_path: Path, env: dict[str, str], stubs: dict[str, str]) -> dict[str, str]:
    """Run a step's script as GitHub does (bash -eo pipefail) with `stubs` ({command: shell body}) ahead of the real
    commands on PATH, and return what it wrote to `$GITHUB_OUTPUT`."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for command, body in stubs.items():
        stub = bindir / command
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)
    output = tmp_path / "github_output"
    output.touch()
    subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        env={"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "GITHUB_OUTPUT": str(output), **env},
        check=True,
        capture_output=True,
        text=True,
    )
    return dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
