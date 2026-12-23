"""Shared language is learned, ordered and separate from exact sensory forms."""

from copy import deepcopy

import pytest
import torch

from cliste.codecs.language import (
    CommonLanguageInput,
    LanguageCenter,
    SharedLanguageModel,
    TextProcessor,
    VisualSemanticHead,
    tokenize_texts,
)

IDENTITY = ("a" * 64, "b" * 64)


@pytest.fixture(autouse=True)
def deterministic_small_test():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        yield
    torch.set_num_threads(before)


def test_default_language_representations_use_the_common_width():
    model = SharedLanguageModel()
    assert model.encode_text(tokenize_texts(["a test"])).shape == (1, 2048)
    assert model.encode_image(torch.zeros(1, 32, 256)).shape == (1, 2048)
    assert TextProcessor().dim == 2048
    assert LanguageCenter().dim == 2048
    assert VisualSemanticHead().dim == 2048


def test_unicode_punctuation_numbers_and_whitespace_survive_exact_form():
    text = "  Cliste\tnaïve 你好 🐈\n42.5! \x00"
    batch = tokenize_texts([text, " \t\n"])
    assert batch.forms == (text.encode("utf-8"), b" \t\n")
    units = [
        bytes((row[:length] - 1).tolist()).decode("utf-8")
        for row, length in zip(batch.tokens[0], batch.byte_lengths[0])
        if length
    ]
    assert units == ["Cliste", "naïve", "你好", "🐈", "42", ".", "5", "!", "\x00"]
    assert not batch.mask[1].any()
    moved = batch.to("cpu")
    assert moved.forms == batch.forms
    saved = batch.state()
    saved["tokens"].zero_()
    assert batch.tokens.any()


@pytest.mark.parametrize(
    "text,kwargs", [("one two three", {"max_units": 2}), ("éé", {"max_unit_bytes": 3})]
)
def test_resource_limits_fail_visibly_without_truncating(text, kwargs):
    with pytest.raises(ValueError, match="no truncation"):
        tokenize_texts([text], **kwargs)


def test_padding_does_not_change_unit_or_semantic_representations():
    model = SharedLanguageModel(dim=64)
    single = tokenize_texts(["cup above plate"])
    together = tokenize_texts(
        ["cup above plate", "some substantiallylonger words occupy this sequence"]
    )
    alone = model.encode_text(single)
    batched = model.encode_text(together)
    torch.testing.assert_close(alone[0], batched[0], atol=2e-5, rtol=2e-5)
    processor = model.text_processor
    first = processor(single.tokens, single.byte_lengths, single.mask)
    second = processor(together.tokens, together.byte_lengths, together.mask)
    torch.testing.assert_close(first.units[0], second.units[0, :3], atol=1e-5, rtol=1e-5)


def test_ordered_center_distinguishes_role_reversal_while_bag_is_invariant():
    data = tokenize_texts(["cup above plate", "plate above cup"])
    ordered = SharedLanguageModel(dim=128, order_aware=True)
    bag = SharedLanguageModel(dim=128, order_aware=False)
    bag.load_state_dict(ordered.state_dict())
    ordered_values, bag_values = ordered.encode_text(data), bag.encode_text(data)
    torch.testing.assert_close(bag_values[0], bag_values[1], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(ordered_values[0], ordered_values[1], atol=0.01, rtol=0.01)
    # Order sensitivity is a capacity check, not learned relational correctness.
    assert torch.isfinite(ordered_values).all()


def test_center_accepts_common_signals_without_spelling_and_ignores_padding_holes():
    center = LanguageCenter(dim=64)
    units = torch.polar(torch.ones(1, 2, 64), torch.randn(1, 2, 64))
    direct = center(CommonLanguageInput(units, torch.ones(1, 2, dtype=torch.bool)))
    padded = torch.zeros(1, 4, 64, dtype=torch.complex64)
    padded[:, 1] = units[:, 0]
    padded[:, 3] = units[:, 1]
    result = center(CommonLanguageInput(padded, torch.tensor([[False, True, False, True]])))
    torch.testing.assert_close(direct, result)
    with pytest.raises(ValueError, match="CommonLanguageInput"):
        center("cup above plate")


def test_empty_text_is_explicit_no_signal_and_nonempty_outputs_are_unit_fhrr():
    model = SharedLanguageModel(dim=64)
    result = model.encode_text(tokenize_texts(["", "   ", "unknown新词"]))
    assert torch.equal(result[:2], torch.zeros_like(result[:2]))
    torch.testing.assert_close(result[2].abs(), torch.ones(64), atol=1e-6, rtol=1e-6)
    assert torch.isfinite(result).all()


def test_contrastive_gradient_reaches_all_three_learned_components():
    model = SharedLanguageModel(dim=64)
    batch = tokenize_texts(["cat on mat", "dog below table", "person in water"])
    text = model.encode_text(batch)
    image = model.encode_image(torch.randn(3, 32, 256))
    logits = (text @ image.conj().T).real / 64 / 0.1
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(3))
    loss.backward()
    for component in (model.text_processor, model.language_center, model.visual_head):
        gradients = [value.grad for value in component.parameters() if value.requires_grad]
        assert all(value is not None and torch.isfinite(value).all() for value in gradients)
        assert sum(float(value.abs().sum()) for value in gradients) > 0
    assert model.language_center.position_angles.grad is None


def test_visual_semantic_head_preserves_spatial_order_and_rejects_pixels():
    model = SharedLanguageModel(dim=64)
    features = torch.randn(1, 32, 256)
    original = features.clone()
    left = model.encode_image(features)
    right = model.encode_image(features.flip(1))
    assert not torch.allclose(left, right, atol=0.01, rtol=0.01)
    assert torch.equal(features, original)
    with pytest.raises(ValueError, match="spatial readouts"):
        model.encode_image(torch.zeros(1, 3, 64, 64))


def test_exact_form_and_observer_metadata_do_not_supply_semantic_answers():
    model = SharedLanguageModel(dim=64)
    batch = tokenize_texts(["an unfamiliar thing"])
    before = model.encode_text(batch)
    batch.forms = (b"An evaluator's completely different answer",)
    batch.answer = "correct image number 12"
    assert torch.equal(model.encode_text(batch), before)


@pytest.mark.parametrize("problem", ["byte_range", "mask", "padding", "length", "dtype"])
def test_malformed_text_tensors_are_rejected(problem):
    batch = tokenize_texts(["one two", "three"])
    if problem == "byte_range":
        batch.tokens[0, 0, 0] = 257
    elif problem == "mask":
        batch.mask[0, 0] = False
    elif problem == "padding":
        batch.tokens[1, 1, 0] = 3
    elif problem == "length":
        batch.byte_lengths[0, 0] = 99
    else:
        batch.tokens = batch.tokens.float()
    with pytest.raises(ValueError):
        TextProcessor(dim=64)(batch.tokens, batch.byte_lengths, batch.mask)


def test_checkpoint_restores_exact_behavior_and_preserves_rng(tmp_path):
    model = SharedLanguageModel(dim=64, codec_identity=IDENTITY)
    text = tokenize_texts(["cup above plate"])
    features = torch.randn(1, 32, 256)
    before_text, before_image = model.encode_text(text), model.encode_image(features)
    path = tmp_path / "language.pt"
    checksum = model.save(path, metadata=dict(status="experimental"))
    rng = torch.get_rng_state().clone()
    restored = SharedLanguageModel.load(path, codec_identity=IDENTITY, expected_sha256=checksum)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(restored.encode_text(text), before_text)
    assert torch.equal(restored.encode_image(features), before_image)
    assert restored.metadata == dict(status="experimental")
    assert restored.checkpoint_sha256 == checksum
    with pytest.raises(ValueError, match="identity"):
        SharedLanguageModel.load(path, codec_identity=("c" * 64, "b" * 64))
    with pytest.raises(ValueError, match="checksum"):
        SharedLanguageModel.load(path, codec_identity=IDENTITY, expected_sha256="d" * 64)


@pytest.mark.parametrize("problem", ["nan", "shape", "codebook"])
def test_corrupted_checkpoint_weights_fail_before_inference(tmp_path, problem):
    path = tmp_path / "language.pt"
    SharedLanguageModel(dim=64, codec_identity=IDENTITY).save(path)
    saved = torch.load(path, weights_only=True)
    state = deepcopy(saved["state"])
    if problem == "nan":
        state["text_processor.angles.bias"][0] = float("nan")
    elif problem == "shape":
        state["text_processor.angles.bias"] = torch.zeros(3)
    else:
        state["language_center.position_angles"][0] += 0.1
    saved["state"] = state
    torch.save(saved, path)
    with pytest.raises(ValueError):
        SharedLanguageModel.load(path, codec_identity=IDENTITY)
