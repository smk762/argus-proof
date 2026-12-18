"""Property tests for where the archive puts a file back (#233).

When a zipped image goes back to pending, ``archive_run`` restores it to the image's stored path or to the zip
member's basename. Both come from data (a report, a zip), so for any of them ``_restore_dest`` and
``_contained`` must answer None or a location that is inside the run directory once the path is resolved until
it stops changing. The directory tree here holds links of every kind the check has to read through.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from argus_proof.archive import _arcname, _contained, _entry_image_id, _restore_dest
from argus_proof.models import GeneratedImage

MARKER = b"restored"


@pytest.fixture(scope="module")
def tree() -> Iterator[tuple[Path, Path]]:
    """``(run_dir, outside)``: a run directory with links in it, beside a directory nothing may be written to.

    Built once for the module (the tests only read it, and remove the one file they may write)."""
    base = Path(tempfile.mkdtemp(prefix="archive-paths-")).resolve()
    run_dir, outside = base / "run", base / "outside"
    (run_dir / "a" / "b").mkdir(parents=True)
    outside.mkdir()
    (run_dir / "f.png").write_bytes(b"x")
    os.symlink("loop", run_dir / "loop")  # a link to itself
    os.symlink("../outside", run_dir / "out")  # a link out of the run
    os.symlink(str(outside), run_dir / "abs")  # the same, by absolute path
    os.symlink(".", run_dir / "here")  # a link back to the run
    os.symlink("..", run_dir / "a" / "up")
    os.symlink("a/../out", run_dir / "chain")  # a link to a link
    os.symlink("a", run_dir / "in")  # a link that stays inside
    os.symlink("nowhere", run_dir / "dangling")
    os.symlink("ping", run_dir / "pong")
    os.symlink("pong", run_dir / "ping")
    yield run_dir, outside
    shutil.rmtree(base, ignore_errors=True)


SEGMENTS = [
    "a",
    "b",
    "f.png",
    "new",
    "loop",
    "out",
    "abs",
    "here",
    "up",
    "chain",
    "in",
    "dangling",
    "ping",
    "..",
    ".",
    "",
]
rel_paths = st.lists(st.sampled_from(SEGMENTS), max_size=6).map("/".join)
free_text = st.text(st.characters(codec="utf-8", exclude_categories=["Cs"]), max_size=20)


def _settles_inside(dest: Path, run_dir: Path) -> bool:
    """The test's own check: follow *dest* with ``os.path.realpath`` until it stops changing, then compare."""
    current = os.fspath(dest)
    for _ in range(64):
        following = os.path.realpath(current)
        if following == current:
            break
        current = following
    else:
        return False
    root = os.path.realpath(run_dir)
    return current != root and Path(current).is_relative_to(root)


def _files(directory: Path) -> set[str]:
    return {os.path.join(dirpath, name) for dirpath, _dirs, names in os.walk(directory) for name in names}


def _check(dest: Path | None, run_dir: Path, outside: Path) -> None:
    """*dest* is None, or inside the run directory, and writing there puts nothing anywhere else."""
    if dest is None:
        return
    assert _settles_inside(dest, run_dir), dest
    before_outside, before_run = _files(outside), _files(run_dir)
    # The write and the assertions share one cleanup. A write that follows a link out of the run, or that
    # raises after creating a file, must not leave that file behind for the next example.
    try:
        try:
            if not dest.exists():
                dest.write_bytes(MARKER)  # what a restore does with the answer
        except FileNotFoundError:
            pass  # nothing was written: the folder it names is not there
        # Any other OSError fails the test: a path the OS cannot follow (a looping link, a file used as a
        # directory) has to be refused, not handed to a write that raises.
        assert _files(outside) == before_outside
        assert not list(outside.iterdir())
    finally:
        spilled = os.path.realpath(dest)
        fresh = (_files(outside) - before_outside) | (_files(run_dir) - before_run)
        if os.path.isfile(spilled) and spilled not in before_outside and spilled not in before_run:
            fresh.add(spilled)
        for path in fresh:
            if os.path.lexists(path):
                os.unlink(path)


def _image(path: str) -> GeneratedImage:
    return GeneratedImage(image_id="run-1-1", run_id="run-1", seed=1, path=path, width=1, height=1)


@given(rel=rel_paths)
@example(rel="loop/../out")
@example(rel="loop/../out/f")
@example(rel="loop/../abs/f")
@example(rel="loop/../chain/f")
@example(rel="ping/../out/f")
@example(rel="out/f")
@example(rel="a/up/out/f")
@example(rel="here/here/out")
@example(rel="..")
@example(rel="")
@example(rel="a/b/../../..")
def test_contained_answers_none_or_a_path_inside_the_run(tree: tuple[Path, Path], rel: str) -> None:
    run_dir, outside = tree
    candidate = run_dir / rel
    got = _contained(candidate, run_dir)
    assert got is None or got == candidate
    _check(got, run_dir, outside)


@given(rel=rel_paths, rooted=st.sampled_from(["run", "outside", "base", "/", "relative"]))
@example(rel="loop/../out/f", rooted="run")
@example(rel="run/loop/../out/f", rooted="base")
@example(rel="f", rooted="outside")
def test_contained_holds_for_absolute_and_relative_paths_alike(tree: tuple[Path, Path], rel: str, rooted: str) -> None:
    run_dir, outside = tree
    prefix = {"run": run_dir, "outside": outside, "base": run_dir.parent, "/": Path("/"), "relative": Path()}[rooted]
    candidate = prefix / rel
    _check(_contained(candidate, run_dir), run_dir, outside)


@given(text=free_text)
@example(text="a\x00b")
@example(text="~")
@example(text="\\..\\outside")
def test_contained_takes_any_text_without_raising(tree: tuple[Path, Path], text: str) -> None:
    run_dir, outside = tree
    _check(_contained(run_dir / text, run_dir), run_dir, outside)
    _check(_contained(Path(text), run_dir), run_dir, outside)


@given(
    stored=st.one_of(st.none(), rel_paths, free_text),
    stored_under=st.sampled_from(["run", "outside", "relative"]),
    member=st.one_of(rel_paths, rel_paths.map(lambda p: "/" + p), free_text),
)
@example(stored="loop/../out/f", stored_under="run", member="run-1-1.png")
@example(stored="loop/../out", stored_under="run", member="loop/../out")
@example(stored=None, stored_under="run", member="loop/../out")
@example(stored=None, stored_under="run", member="../outside/f")
@example(stored=None, stored_under="run", member="..")
@example(stored=None, stored_under="run", member="out")
@example(stored=None, stored_under="run", member="loop")
@example(stored="f", stored_under="outside", member="x/out")
def test_restore_dest_answers_none_or_a_path_inside_the_run(
    tree: tuple[Path, Path], stored: str | None, stored_under: str, member: str
) -> None:
    run_dir, outside = tree
    prefix = {"run": run_dir, "outside": outside, "relative": Path()}[stored_under]
    img = None if stored is None else _image(str(prefix / stored))
    info = zipfile.ZipInfo(member or "empty")
    info.filename = member  # as read from a zip: ZipInfo() itself would tidy the name
    _check(_restore_dest(img, info, run_dir), run_dir, outside)


names = st.text(st.sampled_from("abcxyz019-_"), min_size=1, max_size=8).map(lambda s: "n" + s)


@given(name=names, suffix=st.sampled_from(["", ".png", ".webp"]), folder=st.sampled_from(["", "a", "a/b", "in"]))
def test_an_image_whose_path_is_in_the_run_is_restored_to_that_path(
    tree: tuple[Path, Path], name: str, suffix: str, folder: str
) -> None:
    """The check refuses what leaves the run, not everything: an ordinary stored path comes back as it is."""
    run_dir, _ = tree
    stored = run_dir / folder / f"{name}{suffix}"
    info = zipfile.ZipInfo(f"run-1-1{suffix}")
    assert _restore_dest(_image(str(stored)), info, run_dir) == stored
    assert _contained(stored, run_dir) == stored


@given(name=names, suffix=st.sampled_from(["", ".png"]), lead=st.sampled_from(["", "x/", "../", "/abs/", "out/"]))
def test_without_a_usable_image_path_the_member_goes_to_its_basename_in_the_run(
    tree: tuple[Path, Path], name: str, suffix: str, lead: str
) -> None:
    run_dir, outside = tree
    info = zipfile.ZipInfo("placeholder")
    info.filename = f"{lead}{name}{suffix}"
    want = run_dir / f"{name}{suffix}"
    assert _restore_dest(None, info, run_dir) == want
    assert _restore_dest(_image(str(outside / "elsewhere.png")), info, run_dir) == want


@pytest.mark.parametrize(
    "rel",
    [
        "loop",
        "loop/x.png",
        "loop/../f.png",
        "ping",
        "ping/x.png",
        "pong/../new.png",
        "f.png/x.png",
        "in/../loop/x",
        "b/../loop",
        "new/../ping",
    ],
)
def test_a_path_the_os_cannot_follow_is_refused(tree: tuple[Path, Path], rel: str) -> None:
    """The same answer on every Python version: ``resolve`` alone gives different ones for a looping link."""
    run_dir, _ = tree
    assert _contained(run_dir / rel, run_dir) is None
    # A restore then falls back to the member's basename in the run.
    info = zipfile.ZipInfo("run-1-1.png")
    assert _restore_dest(_image(str(run_dir / rel)), info, run_dir) == run_dir / "run-1-1.png"


# ── which image a zip entry belongs to ───────────────────────────────────────

# An image id is an opaque handle; a run id may hold dots (``run.v2``), so an id may too.
image_ids = st.text(st.sampled_from("abr12.-_"), min_size=1, max_size=10)
suffixes = st.sampled_from(["", ".png", ".jpg", ".webp"])


@given(image_id=image_ids, stem=names, suffix=suffixes)
@example(image_id="a.b", stem="n1", suffix="")  # a dotted id whose file has no suffix once read back as "a"
@example(image_id="run.v2-3", stem="n1", suffix="")
@example(image_id="run.v2-3", stem="n1", suffix=".png")
def test_a_zip_entry_is_matched_to_the_image_it_was_written_for(image_id: str, stem: str, suffix: str) -> None:
    img = GeneratedImage(
        image_id=image_id, run_id="run-1", seed=1, path=f"/runs/run-1/{stem}{suffix}", width=1, height=1
    )
    assert _arcname(img) == f"{image_id}{suffix}"
    assert _entry_image_id(_arcname(img), {image_id: img}) == image_id


@given(image_id=image_ids.filter(lambda s: not s.startswith(".")), suffix=suffixes.filter(bool))
def test_an_entry_with_a_file_suffix_names_its_image_without_the_run_images(image_id: str, suffix: str) -> None:
    """An entry whose image is no longer listed: the id is the name less its suffix."""
    assert _entry_image_id(f"{image_id}{suffix}") == image_id
    assert _entry_image_id(f"{image_id}{suffix}", {}) == image_id


@given(image_id=image_ids, other=image_ids)
@example(image_id="run.v2-3", other="run-1")
@example(image_id="a.b", other="a")  # both readings are report ids: the split stands, as before
def test_an_entry_without_a_file_suffix_names_its_image_from_the_report_ids(image_id: str, other: str) -> None:
    """An entry whose image is not handed over this time, written for a file with no suffix: the report's ids
    say whose it is, where the split alone would cut a dotted id short."""
    known = {image_id, other}
    suffix = Path(image_id).suffix
    split = image_id[: -len(suffix)] if suffix else image_id
    want = split if split in known else image_id
    assert _entry_image_id(image_id, {}, known) == want
    if split not in known:
        assert _entry_image_id(image_id, {}, {image_id: True}) == image_id


def test_a_write_that_raises_does_not_leave_a_file_outside_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short write that already created a file outside the run must not leave it there."""
    run_dir, outside = tmp_path / "run", tmp_path / "outside"
    run_dir.mkdir()
    outside.mkdir()
    dest = run_dir / "new.png"

    def spill(self: Path, data: bytes) -> None:
        fd = os.open(outside / "ghost", os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        raise OSError("short write")

    monkeypatch.setattr(Path, "write_bytes", spill)
    with pytest.raises(OSError, match="short write"):
        _check(dest, run_dir, outside)
    assert list(outside.iterdir()) == []
