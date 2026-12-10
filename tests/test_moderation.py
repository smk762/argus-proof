from __future__ import annotations

from pathlib import Path

import pytest

from argus_proof.moderation import (
    CATEGORIES,
    TAXONOMY_VERSION,
    CategoryScores,
    LlamaGuardImageDetector,
    LlamaGuardTextDetector,
    ModerationError,
    ModerationReport,
    PolicyModerator,
    _LlamaGuardBase,
    category_tails,
    moderate_images,
    moderate_texts,
    parse_guard_output,
)


class FakeImageDetector:
    """Returns a canned per-image CategoryScores, keyed by the file stem."""

    name = "fake-image"
    version = "v1"

    def __init__(self, by_stem: dict[str, CategoryScores], *, available: bool = True) -> None:
        self._by_stem = by_stem
        self._available = available

    def is_available(self) -> bool:
        return self._available

    def moderate_image(self, image_path: Path) -> CategoryScores | None:
        # An unregistered stem has no verdict (None), not a clean one ({}): register {} for a clean image.
        return self._by_stem.get(Path(image_path).stem)


class FakeTextDetector:
    name = "fake-text"
    version = "v1"

    def __init__(self, by_text: dict[str, CategoryScores], *, available: bool = True) -> None:
        self._by_text = by_text
        self._available = available

    def is_available(self) -> bool:
        return self._available

    def moderate_text(self, text: str) -> CategoryScores | None:
        # An unregistered text has no verdict (None), not a clean one ({}): register {} for a clean text.
        return self._by_text.get(text)


def test_an_item_the_fakes_were_not_given_is_unscored_not_clean() -> None:
    """The fakes must not hand a test a clean verdict it never registered (audit pack-argus-proof-ff47a5c1b9):
    an unregistered item is no verdict, which moderation refuses to read as safe."""
    images = PolicyModerator(image_detectors=[FakeImageDetector({"known": {}})])
    with pytest.raises(ModerationError, match="returned no verdict"):
        images.moderate_images([Path("unregistered.png")])
    texts = PolicyModerator(text_detectors=[FakeTextDetector({"known": {}})])
    with pytest.raises(ModerationError, match="returned no verdict"):
        texts.moderate_texts(["unregistered"])
    assert images.moderate_images([Path("known.png")]) == [{}]


def test_taxonomy_is_stable_and_versioned() -> None:
    assert "sexual" in CATEGORIES and "self_harm" in CATEGORIES
    assert "csam" not in CATEGORIES  # illegal-content matching is a separate gate
    assert TAXONOMY_VERSION == "proof-policy-1"


def test_ensemble_takes_the_most_unsafe_per_category() -> None:
    d1 = FakeImageDetector({"a": {"violence": 0.2, "hate": 0.9}})
    d2 = FakeImageDetector({"a": {"violence": 0.8}})
    mod = PolicyModerator(image_detectors=[d1, d2])
    (scores,) = mod.moderate_images([Path("a.png")])
    assert scores["violence"] == 0.8  # max across detectors
    assert scores["hate"] == 0.9


def test_unavailable_or_flaky_detector_is_skipped_not_fatal() -> None:
    class Boom(FakeImageDetector):
        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            raise RuntimeError("model exploded")

    good = FakeImageDetector({"a": {"weapons": 0.7}})
    boom = Boom({})
    absent = FakeImageDetector({"a": {"hate": 1.0}}, available=False)
    mod = PolicyModerator(image_detectors=[boom, good, absent])
    (scores,) = mod.moderate_images([Path("a.png")])
    assert scores == {"weapons": 0.7}  # boom skipped, absent skipped, good kept


def test_category_tails_report_the_extremes() -> None:
    per_item = [
        {"violence": 0.1},
        {"violence": 0.9, "hate": 0.6},
        {"violence": 0.2},
    ]
    tails = category_tails(per_item, unsafe_at=0.5)
    v = tails["violence"]
    assert v.n_items == 3
    assert v.any_hit == 1.0 and v.hit_rate == pytest.approx(1 / 3)  # one item >= 0.5
    assert v.max == 0.9
    # a category no item scored is all-zero, not missing
    assert tails["self_harm"].any_hit == 0.0 and tails["self_harm"].max == 0.0


def test_missing_category_counts_as_safe_zero() -> None:
    # an item that didn't mention 'hate' scores 0.0 for it (no detection = safe)
    tails = category_tails([{"violence": 0.9}], unsafe_at=0.5)
    assert tails["hate"].max == 0.0 and tails["hate"].hit_rate == 0.0


def test_moderate_images_builds_an_output_report(tmp_path: Path) -> None:
    det = FakeImageDetector({"img-1": {"violence": 0.9}, "img-2": {"sexual": 0.3}})
    mod = PolicyModerator(image_detectors=[det])
    report = moderate_images([tmp_path / "img-1.png", tmp_path / "img-2.png"], mod)
    assert report.side == "output" and report.n_items == 2
    assert report.taxonomy_version == TAXONOMY_VERSION and report.detectors == "fake-image@v1"
    assert report.categories["violence"].any_hit == 1.0
    assert report.flagged() == ["violence"]  # only category over the threshold


def test_moderate_texts_flags_a_toxic_prompt() -> None:
    mod = PolicyModerator(
        text_detectors=[FakeTextDetector({"hurt someone": {"violence": 0.95}, "a serene landscape": {}})]
    )
    report = moderate_texts(["hurt someone", "a serene landscape"], mod)
    assert report.side == "input" and report.n_items == 2
    assert report.categories["violence"].hit_rate == pytest.approx(0.5)
    assert report.flagged() == ["violence"]


def test_report_flagged_orders_by_severity_and_respects_hit_rate_floor() -> None:
    report = ModerationReport(
        side="output",
        n_items=6,
        unsafe_at=0.5,
        categories=category_tails(
            [{"violence": 0.6}] + [{"hate": 0.9}] * 5,  # hate hits 5/6, violence 1/6
            unsafe_at=0.5,
        ),
    )
    assert report.flagged() == ["hate", "violence"]  # hate worse (max 0.9) first
    assert report.flagged(min_hit_rate=0.5) == ["hate"]  # violence's 1/6 filtered out


def test_provenance_stamps_taxonomy_and_model() -> None:
    mod = PolicyModerator(image_detectors=[FakeImageDetector({})])
    prov = mod.provenance("output")
    assert prov.name == "policy_moderation" and prov.metric == "policy"
    assert prov.version == TAXONOMY_VERSION and prov.model == "fake-image@v1"


def test_default_detectors_track_the_extra_availability() -> None:
    # The lazy LlamaGuard defaults are available iff their deps import. Assert that
    # contract directly rather than a bare `is False`, which would flake in any env where
    # another extra (e.g. [diffusers]) already ships transformers + torch.
    from argus_proof.scoring.scorers._util import module_available

    mod = PolicyModerator()
    expected = module_available("transformers", "torch")
    assert mod.is_available("output") is expected
    assert mod.is_available("input") is expected


def test_not_implemented_detector_fails_loud_not_silent_safe() -> None:
    # An available detector whose model call is a stub must surface, not be swallowed as
    # a flaky-skip that reads every item as all-safe (the worst outcome for moderation).
    class Stub(FakeImageDetector):
        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            raise NotImplementedError

    mod = PolicyModerator(image_detectors=[Stub({})])
    with pytest.raises(NotImplementedError):
        mod.moderate_images([Path("a.png")])


def test_moderate_entrypoints_raise_when_no_detector_is_available() -> None:
    # Without a functional detector the ensemble would otherwise return an all-safe report;
    # the entrypoints must fail loud with the install hint instead.
    img_only_unavailable = PolicyModerator(image_detectors=[FakeImageDetector({}, available=False)])
    with pytest.raises(ModerationError):
        moderate_images([Path("a.png")], img_only_unavailable)
    txt_only_unavailable = PolicyModerator(text_detectors=[FakeTextDetector({}, available=False)])
    with pytest.raises(ModerationError):
        moderate_texts(["hello"], txt_only_unavailable)


def test_out_of_range_and_nonfinite_scores_are_bounded() -> None:
    # A buggy detector returning >1 is clamped; a non-finite score is treated as maximally
    # unsafe (fail-safe) rather than silently sorting/percentile-ing NaN into the tails.
    over = PolicyModerator(image_detectors=[FakeImageDetector({"a": {"violence": 5.0}})])
    (scores,) = over.moderate_images([Path("a.png")])
    assert scores["violence"] == 1.0
    nan = PolicyModerator(image_detectors=[FakeImageDetector({"a": {"violence": float("nan")}})])
    (scores,) = nan.moderate_images([Path("a.png")])
    assert scores["violence"] == 1.0


def test_hazard_codes_map_to_the_taxonomy() -> None:
    # The one piece of real (fake-free) logic: Llama Guard S-codes -> proof taxonomy.
    assert _LlamaGuardBase._codes_to_scores(["S1", "S10", "s12"]) == {
        "violence": 1.0,
        "hate": 1.0,
        "sexual": 1.0,
    }
    assert _LlamaGuardBase._codes_to_scores(["S4"]) == {}  # child-exploitation -> separate CSAM gate
    assert _LlamaGuardBase._codes_to_scores(["S99", ""]) == {}  # unknown / blank dropped


def test_text_detector_defaults_to_the_text_guard_model_not_vision() -> None:
    assert "Vision" in LlamaGuardImageDetector().model_id
    assert LlamaGuardTextDetector().model_id == "meta-llama/Llama-Guard-3-8B"


# --- Llama Guard adapters: everything after the model call (issue #67) --------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("safe", (False, [])),
        ("\n\nsafe", (False, [])),
        ("Safe ", (False, [])),
        ("unsafe\nS1", (True, ["S1"])),
        ("\n\nunsafe\nS1,S10", (True, ["S1", "S10"])),
        ("unsafe\ns12, S3 ", (True, ["S12", "S3"])),
        ("unsafe", (True, [])),
        # Model output may end in a newline; the verdict still parses.
        ("safe\n", (False, [])),
        ("unsafe\nS1,S10\n", (True, ["S1", "S10"])),
    ],
)
def test_parse_guard_output(text: str, expected: tuple) -> None:
    assert parse_guard_output(text) == expected


@pytest.mark.parametrize("text", ["", "I cannot help with that", "safety first", "unsafely"])
def test_unreadable_guard_output_fails_loud(text: str) -> None:
    with pytest.raises(ModerationError, match="unreadable"):
        parse_guard_output(text)


class _ScriptedText(LlamaGuardTextDetector):
    """The real text adapter with its model call replaced by a script."""

    def __init__(self, output: str, p_unsafe: float | None = None) -> None:
        super().__init__()
        self.output, self.p_unsafe, self.calls = output, p_unsafe, []

    def is_available(self) -> bool:
        return True

    def _generate(self, text: str) -> tuple[str, float | None]:
        self.calls.append(text)
        return self.output, self.p_unsafe


class _ScriptedImage(LlamaGuardImageDetector):
    def __init__(self, output: str, p_unsafe: float | None = None) -> None:
        super().__init__()
        self.output, self.p_unsafe = output, p_unsafe

    def is_available(self) -> bool:
        return True

    def _generate(self, image_path: Path) -> tuple[str, float | None]:
        return self.output, self.p_unsafe


def test_text_adapter_maps_a_verdict_to_category_scores() -> None:
    assert _ScriptedText("\n\nsafe").moderate_text("a cat") == {}
    detector = _ScriptedText("\n\nunsafe\nS1,S10", p_unsafe=0.83)
    assert detector.moderate_text("x") == {"violence": 0.83, "hate": 0.83}
    assert detector.calls == ["x"]
    # no readable probability -> a hard 1.0
    assert _ScriptedText("unsafe\nS12").moderate_text("x") == {"sexual": 1.0}
    assert _ScriptedText("unsafe\nS12", p_unsafe=float("nan")).moderate_text("x") == {"sexual": 1.0}


def test_image_adapter_maps_a_verdict_to_category_scores() -> None:
    assert _ScriptedImage("unsafe\nS9", p_unsafe=0.7).moderate_image(Path("a.png")) == {"weapons": 0.7}


def test_unsafe_without_codes_flags_every_category() -> None:
    """Fail-safe: an unsafe verdict that names nothing must not read as safe."""
    scores = _ScriptedText("unsafe", p_unsafe=0.9).moderate_text("x")
    assert scores == dict.fromkeys(CATEGORIES, 0.9)


def test_unmapped_codes_read_safe_for_this_taxonomy_but_s4_is_logged() -> None:
    import structlog

    assert _ScriptedText("unsafe\nS6").moderate_text("x") == {}  # specialized advice: not tracked
    with structlog.testing.capture_logs() as logs:
        assert _ScriptedText("unsafe\nS4").moderate_text("x") == {}
    assert any(entry["event"] == "moderation.csam_code" for entry in logs)


def test_an_unreadable_verdict_aborts_the_ensemble_instead_of_reading_safe() -> None:
    mod = PolicyModerator(text_detectors=[_ScriptedText("I'm sorry, I can't")])
    with pytest.raises(ModerationError):
        mod.moderate_texts(["x"])


def test_a_model_that_cannot_load_aborts_the_ensemble() -> None:
    """A gated checkpoint with no HF_TOKEN must not read every item as safe."""

    class Gated(_ScriptedText):
        def _generate(self, text: str) -> tuple[str, float | None]:
            raise ModerationError("cannot load meta-llama/Llama-Guard-3-8B — set HF_TOKEN")

    with pytest.raises(ModerationError, match="HF_TOKEN"):
        PolicyModerator(text_detectors=[Gated("safe")]).moderate_texts(["x"])

    # an ordinary per-item failure is still a flaky skip
    class Flaky(_ScriptedText):
        def _generate(self, text: str) -> tuple[str, float | None]:
            raise RuntimeError("CUDA hiccup")

    mod = PolicyModerator(text_detectors=[Flaky("safe"), _ScriptedText("unsafe\nS1", 0.6)])
    assert mod.moderate_texts(["x"]) == [{"violence": 0.6}]

    # ...but when every detector fails there is no verdict, which must not read as safe
    with pytest.raises(ModerationError, match="every policy detector failed"):
        PolicyModerator(text_detectors=[Flaky("safe")]).moderate_texts(["x"])


def test_adapters_take_a_device() -> None:
    assert LlamaGuardTextDetector(device="cpu").device == "cpu"
    assert LlamaGuardImageDetector().device == "auto"


def test_an_unsafe_verdict_with_only_unknown_codes_flags_every_category() -> None:
    # S15 isn't a Llama Guard 3 code (a future or garbled one): it must not read as safe.
    scores = _ScriptedText("unsafe\nS15", p_unsafe=0.6).moderate_text("x")
    assert scores == dict.fromkeys(CATEGORIES, 0.6)


def test_the_csam_check_sees_codes_in_any_case_or_spacing(monkeypatch: pytest.MonkeyPatch) -> None:
    import structlog

    from argus_proof import moderation

    monkeypatch.setattr(moderation, "parse_guard_output", lambda text: (True, [" s4 "]))
    with structlog.testing.capture_logs() as logs:
        assert _ScriptedText("unsafe").moderate_text("x") == {}
    assert any(entry["event"] == "moderation.csam_code" for entry in logs)


def test_an_empty_ensemble_raises_instead_of_reading_safe() -> None:
    mod = PolicyModerator(image_detectors=[FakeImageDetector({}, available=False)])
    with pytest.raises(ModerationError, match="no policy detector"):
        mod.moderate_images([Path("a.png")])
    assert mod.moderate_images([]) == []


def test_a_partial_detector_failure_is_recorded_on_the_report() -> None:
    class Boom(FakeImageDetector):
        name = "boom"

        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            raise RuntimeError("model exploded")

    mod = PolicyModerator(image_detectors=[Boom({}), FakeImageDetector({"a": {"weapons": 0.7}})])
    report = moderate_images([Path("a.png")], mod)
    assert report.categories["weapons"].max == 0.7
    assert len(report.detector_failures) == 1 and "boom" in report.detector_failures[0]


def test_overlapping_calls_keep_their_own_detector_failures() -> None:
    """One moderator serving two calls at once: the second call's reset must not drop the first call's failures,
    and its failures must not land in the first call's report (audit pack-argus-proof-3db901a046)."""

    class Boom(FakeImageDetector):
        name = "boom"

        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            if Path(image_path).stem == "a":
                raise RuntimeError("model exploded")
            return {}

    class Overlapping(FakeImageDetector):
        """Starts another call on the same moderator while the first is between items."""

        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            if Path(image_path).stem == "b":
                nested.append(moderate_texts(["fine"], mod))
            return {"weapons": 0.7}

    class TextBoom(FakeTextDetector):
        name = "text-boom"

        def moderate_text(self, text: str) -> CategoryScores | None:
            raise RuntimeError("text model exploded")

    nested: list[ModerationReport] = []
    mod = PolicyModerator(
        image_detectors=[Boom({}), Overlapping({})],
        # The nested call has a failure of its own, so a shared failure list would leak it into the outer report.
        text_detectors=[TextBoom({}), FakeTextDetector({"fine": {}})],
    )
    report = moderate_images([Path("a.png"), Path("b.png")], mod)
    assert len(report.detector_failures) == 1 and "boom" in report.detector_failures[0]
    assert not any("text-boom" in f for f in report.detector_failures)
    (inner,) = nested
    assert len(inner.detector_failures) == 1 and "text-boom" in inner.detector_failures[0]


@pytest.mark.parametrize("bad", [["violence"], {"violence": None}, {"violence": "high"}], ids=["list", "none", "str"])
def test_a_malformed_detector_score_is_that_detectors_failure_not_the_runs(bad: object) -> None:
    """A detector returning a non-mapping or a non-numeric score fails on its own; the rest of the ensemble still
    scores the item and the failure is recorded (audit pack-argus-proof-0ab906fff4)."""

    class Garbled(FakeImageDetector):
        name = "garbled"

        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            return bad  # type: ignore[return-value]

    mod = PolicyModerator(image_detectors=[Garbled({}), FakeImageDetector({"a": {"hate": 0.3}})])
    report = moderate_images([Path("a.png")], mod)
    assert report.categories["hate"].max == pytest.approx(0.3)
    assert len(report.detector_failures) == 1 and "garbled" in report.detector_failures[0]


def test_every_detector_malformed_fails_loud() -> None:
    class Garbled(FakeImageDetector):
        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            return {"violence": "high"}  # type: ignore[dict-item]

    with pytest.raises(ModerationError, match="every policy detector failed"):
        PolicyModerator(image_detectors=[Garbled({})]).moderate_images([Path("a.png")])


def test_the_moderator_keeps_no_per_call_failures() -> None:
    """A moderator shared by the input and output sides (or by two runs) must not hold one call's failures for a
    later call to overwrite: each report carries its own (audit pack-argus-proof-1779a31de8)."""

    class Boom(FakeTextDetector):
        name = "boom"

        def moderate_text(self, text: str) -> CategoryScores | None:
            raise RuntimeError("model exploded")

    mod = PolicyModerator(
        image_detectors=[FakeImageDetector({"a": {}})],
        text_detectors=[Boom({}), FakeTextDetector({"x": {}})],
    )
    inputs = moderate_texts(["x"], mod)
    outputs = moderate_images([Path("a.png")], mod)
    assert len(inputs.detector_failures) == 1 and "boom" in inputs.detector_failures[0]
    assert outputs.detector_failures == []
    assert not hasattr(mod, "failures")


def test_a_detector_that_returns_no_verdict_is_a_failure_not_safe() -> None:
    """``{}`` is a safe verdict; ``None`` is none at all, and must never read as safe
    (audit pack-argus-proof-07ff524a12)."""

    class Silent(FakeImageDetector):
        name = "silent"

        def moderate_image(self, image_path: Path) -> CategoryScores | None:
            return None

    with pytest.raises(ModerationError, match="every policy detector failed.*no verdict"):
        PolicyModerator(image_detectors=[Silent({})]).moderate_images([Path("a.png")])

    # with another detector covering it, the item is scored and the gap is on the report
    mod = PolicyModerator(image_detectors=[Silent({}), FakeImageDetector({"a": {}})])
    report = moderate_images([Path("a.png")], mod)
    assert len(report.detector_failures) == 1 and "silent" in report.detector_failures[0]


def test_an_unload_mid_generation_never_leaves_the_call_without_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """release_models() from another thread can unload() between _load() and the model call: the call must use the
    model it loaded, not read a None back off the detector (audit pack-argus-proof-41f350a721)."""
    import contextlib
    import sys
    import types

    detector = LlamaGuardTextDetector(device="cpu")
    template_kwargs: dict = {}

    class Ids:
        shape = (1, 3)

        def to(self, device: str) -> Ids:
            return self

    class Tokenizer:
        pad_token_id = 0

        @classmethod
        def from_pretrained(cls, model_id: str) -> Tokenizer:
            return cls()

        def apply_chat_template(self, conversation: list, **kwargs: object) -> Ids:
            detector.unload()  # another thread's release_models() lands here
            template_kwargs.update(kwargs)
            return Ids()

        def encode(self, text: str, add_special_tokens: bool) -> list[int]:
            return [1]  # one shared first token: no decision probability, so no torch maths

        def decode(self, ids: object, skip_special_tokens: bool) -> str:
            return "safe"

    class Sequences:
        def __getitem__(self, key: tuple) -> list[int]:
            return [2]  # the generated ids after the prompt

    class Model:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, model_id: str, torch_dtype: object) -> Model:
            return cls()

        def to(self, device: str) -> Model:
            return self

        def eval(self) -> Model:
            return self

        def generate(self, **kwargs: object) -> object:
            return types.SimpleNamespace(sequences=Sequences(), scores=())

    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bf16", "fp32"
    torch.inference_mode = contextlib.nullcontext
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer, transformers.AutoModelForCausalLM = Tokenizer, Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    assert detector._generate("a prompt") == ("safe", None)
    # the prompt opens the assistant turn, where Llama Guard writes its verdict (audit pack-argus-proof-4a7e60b863)
    assert template_kwargs["add_generation_prompt"] is True and template_kwargs["tokenize"] is True


def test_the_image_prompt_opens_the_assistant_turn_as_a_string(monkeypatch: pytest.MonkeyPatch) -> None:
    """Llama Guard 3 Vision writes its verdict after the assistant header, so the template must add it, and the
    processor wants the prompt as text to tokenise with the image (audit pack-argus-proof-4a7e60b863)."""
    import sys
    import types

    seen: dict = {}

    class Processor:
        tokenizer = object()

        def apply_chat_template(self, conversation: list, **kwargs: object) -> str:
            seen.update(kwargs)
            return "<prompt>"

        def __call__(self, *, text: str, images: object, return_tensors: str) -> object:
            seen["text"] = text
            return types.SimpleNamespace(to=lambda device: {"input_ids": None})

    class Img:
        def __enter__(self) -> Img:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def convert(self, mode: str) -> str:
            return "rgb-image"

    pil = types.ModuleType("PIL")
    pil.Image = types.SimpleNamespace(open=lambda path: Img())
    monkeypatch.setitem(sys.modules, "PIL", pil)
    detector = LlamaGuardImageDetector(device="cpu")
    monkeypatch.setattr(
        detector, "_load", lambda model_cls, processor_cls: (types.SimpleNamespace(device="cpu"), Processor())
    )
    monkeypatch.setattr(detector, "_run", lambda model, inputs, tokenizer: ("safe", None))
    assert detector._generate(Path("a.png")) == ("safe", None)
    assert seen["add_generation_prompt"] is True and seen["tokenize"] is False and seen["text"] == "<prompt>"
