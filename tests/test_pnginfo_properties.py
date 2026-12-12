"""Property tests for the PNG metadata reader (#233).

``read_text_chunks`` and ``read_dimensions`` read bytes a generation backend returned, so they must take any
bytes without raising, give back exactly the text a well-formed file carries, and leave out a chunk that
inflates past the cap while still reading the others.
"""

from __future__ import annotations

import struct
import zlib

from hypothesis import example, given, settings
from hypothesis import strategies as st
from pnghelpers import _SIG, _chunk, make_png

from argus_proof.backends.pnginfo import MAX_TEXT_BYTES, read_dimensions, read_text_chunks

# PNG keywords and tEXt/zTXt text are Latin-1; a keyword ends at the first NUL, so it holds none.
latin1 = st.characters(codec="latin-1")
keywords = st.text(st.characters(codec="latin-1", exclude_characters="\x00"), max_size=12)
latin1_text = st.text(latin1, max_size=80)
utf8_text = st.text(st.characters(codec="utf-8", exclude_categories=["Cs"]), max_size=80)
no_nul_bytes = st.binary(max_size=8).map(lambda b: b.replace(b"\x00", b"-"))


@st.composite
def text_chunks(draw: st.DrawFn) -> tuple[bytes, str, str]:
    """One text chunk as ``(chunk bytes, keyword, text)``, of any of the three kinds."""
    keyword = draw(keywords)
    kind = draw(st.sampled_from(["tEXt", "zTXt", "iTXt", "iTXt-compressed"]))
    key = keyword.encode("latin-1") + b"\x00"
    if kind == "tEXt":
        text = draw(latin1_text)
        return _chunk(b"tEXt", key + text.encode("latin-1")), keyword, text
    if kind == "zTXt":
        text = draw(latin1_text)
        return _chunk(b"zTXt", key + b"\x00" + zlib.compress(text.encode("latin-1"))), keyword, text
    text = draw(utf8_text)
    payload = text.encode("utf-8")
    compressed = kind == "iTXt-compressed"
    head = key + (b"\x01" if compressed else b"\x00") + b"\x00"
    head += draw(no_nul_bytes) + b"\x00" + draw(no_nul_bytes) + b"\x00"
    return _chunk(b"iTXt", head + (zlib.compress(payload) if compressed else payload)), keyword, text


# A chunk the reader has no interest in, between the text chunks.
other_chunks = st.builds(_chunk, st.sampled_from([b"IDAT", b"pHYs", b"tIME", b"gAMA"]), st.binary(max_size=40))


def _png(chunks: list[bytes], width: int = 8, height: int = 8) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return _SIG + _chunk(b"IHDR", ihdr) + b"".join(chunks) + _chunk(b"IEND", b"")


def _oversized(kind: str, keyword: str, size: int) -> bytes:
    """A compressed text chunk whose text is *size* bytes long."""
    key = keyword.encode("latin-1") + b"\x00"
    packed = zlib.compress(b"A" * size)
    if kind == "zTXt":
        return _chunk(b"zTXt", key + b"\x00" + packed)
    return _chunk(b"iTXt", key + b"\x01\x00" + b"\x00" + b"\x00" + packed)


# ── any bytes ────────────────────────────────────────────────────────────────

anything = st.one_of(
    st.binary(max_size=300),
    st.binary(max_size=300).map(lambda b: _SIG + b),
    # A chunk header that claims any length and any type, over whatever follows.
    st.builds(
        lambda length, ctype, rest: _SIG + struct.pack(">I", length) + ctype + rest,
        st.integers(0, 2**32 - 1),
        st.sampled_from([b"tEXt", b"zTXt", b"iTXt", b"IHDR", b"IEND"]),
        st.binary(max_size=120),
    ),
    # Text chunks with any body at all: no separator, a missing field, a bad deflate stream, bad UTF-8.
    st.lists(st.builds(_chunk, st.sampled_from([b"tEXt", b"zTXt", b"iTXt"]), st.binary(max_size=60)), max_size=5).map(
        _png
    ),
)


@given(anything)
@example(b"")
@example(_SIG)
@example(_SIG + b"\x00" * 15)  # shorter than an IHDR
@example(_png([_chunk(b"iTXt", b"k\x00")]))  # nothing after the keyword
@example(_png([_chunk(b"zTXt", b"k\x00\x00not-deflate")]))
@example(_png([_chunk(b"iTXt", b"k\x00\x00\x00\x00\x00\xff\xfe")]))  # not UTF-8
def test_no_bytes_make_the_readers_raise(data: bytes) -> None:
    chunks = read_text_chunks(data)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in chunks.items())
    dims = read_dimensions(data)
    assert dims is None or (len(dims) == 2 and all(0 <= d < 2**32 for d in dims))
    if not data.startswith(_SIG):
        assert chunks == {} and dims is None


@given(st.data())
def test_a_damaged_png_never_raises(data: st.DataObject) -> None:
    """A well-formed file cut short or with bytes overwritten: still no exception."""
    chunks = data.draw(st.lists(text_chunks(), max_size=4))
    png = bytearray(_png([c for c, _, _ in chunks]))
    for _ in range(data.draw(st.integers(0, 4))):
        png[data.draw(st.integers(0, len(png) - 1))] = data.draw(st.integers(0, 255))
    cut = bytes(png[: data.draw(st.integers(0, len(png)))])
    read_text_chunks(cut)
    read_dimensions(cut)


# ── round trip ───────────────────────────────────────────────────────────────


@given(
    st.lists(st.one_of(text_chunks(), other_chunks.map(lambda c: (c, None, None))), max_size=8),
    st.integers(0, 2**32 - 1),
    st.integers(0, 2**32 - 1),
)
def test_text_chunks_read_back_as_written(chunks: list[tuple], width: int, height: int) -> None:
    png = _png([c for c, _, _ in chunks], width, height)
    # A keyword written twice keeps its last text, like any later write to one key.
    want = {keyword: text for _, keyword, text in chunks if keyword is not None}
    assert read_text_chunks(png) == want
    assert read_dimensions(png) == (width, height)


@given(st.dictionaries(keywords, latin1_text, max_size=5), st.integers(1, 4096), st.integers(1, 4096))
def test_the_shared_png_helper_round_trips(text: dict[str, str], width: int, height: int) -> None:
    png = make_png(width, height, text)
    assert read_text_chunks(png) == text
    assert read_dimensions(png) == (width, height)


@given(st.lists(text_chunks(), max_size=4), st.data())
def test_chunks_after_iend_are_not_read(chunks: list[tuple], data: st.DataObject) -> None:
    trailing = data.draw(st.lists(text_chunks(), min_size=1, max_size=3))
    png = _png([c for c, _, _ in chunks]) + b"".join(c for c, _, _ in trailing)
    assert read_text_chunks(png) == {keyword: text for _, keyword, text in chunks}


# ── the inflate cap ──────────────────────────────────────────────────────────


@settings(max_examples=15)
@given(
    st.lists(text_chunks(), max_size=4),
    st.sampled_from(["zTXt", "iTXt"]),
    st.integers(1, 4096),
    st.data(),
)
def test_a_chunk_that_inflates_past_the_cap_is_left_out_and_the_rest_are_read(
    chunks: list[tuple], kind: str, over: int, data: st.DataObject
) -> None:
    keyword = "too-big"  # 7 characters and unique: the generated keywords can't shadow it
    assert all(k != keyword for _, k, _ in chunks)
    at = data.draw(st.integers(0, len(chunks)))
    bodies = [c for c, _, _ in chunks]
    bodies.insert(at, _oversized(kind, keyword, MAX_TEXT_BYTES + over))
    got = read_text_chunks(_png(bodies))
    assert got == {k: text for _, k, text in chunks}
    assert keyword not in got


def test_a_chunk_of_exactly_the_cap_is_read() -> None:
    for kind in ("zTXt", "iTXt"):
        got = read_text_chunks(_png([_oversized(kind, "at-cap", MAX_TEXT_BYTES)]))
        assert got == {"at-cap": "A" * MAX_TEXT_BYTES}
