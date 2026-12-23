"""Visual candidate selection in a mixed ordinary/visual occurrence history."""

import pytest
import torch

from cliste.core.tensors import byte_equal
from cliste.life.visual.region_search import search_history_vector, search_history_vectors
from cliste.life.visual.recurrence import RecurrenceConfig
from cliste.life.visual.recurrence_alignment import associate_pieces_aligned
from cliste.life.visual.perception import create_visual_mind
from test_native_working_operations import codec, execution, picture  # noqa: F401

# ruff: noqa: F811


def test_regional_scores_and_association_keep_actual_common_ordinals(codec):
    first, second = picture(1), picture(2)
    baseline = create_visual_mind(codec, max_patterns=8, margin_threshold=0)
    baseline.observe_batch([first, second], acquire=False)
    cue = baseline.perception.history.dense_percept_at(1).raw[0]
    expected = baseline.perception.search_vector(cue)
    assert expected["status"] == "accepted" and expected["episode"] == 1

    mixed = create_visual_mind(codec, max_patterns=8, margin_threshold=0)
    mixed.memory.observe(cue)
    assert mixed.observe(first, acquire=False) == 1
    mixed.memory.observe(cue)
    assert mixed.observe(second, acquire=False) == 3
    mixed.memory.observe(cue)
    actual = mixed.perception.recall_vector(cue)
    assert actual["status"] == expected["status"] and actual["episode"] == 3
    assert actual["scores"] == [None, expected["scores"][0], None, expected["scores"][1], None]
    assert actual["regions"] == [-1, expected["regions"][0], -1, expected["regions"][1], -1]
    assert actual["margin"] == expected["margin"]
    assert mixed.working.episode == 3
    assert byte_equal(
        mixed.working.content.raw, baseline.perception.history.dense_percept_at(1).raw
    )

    capture = mixed.perception.history.read_view()
    settings = dict(device="cpu", score_threshold=0.40, margin_threshold=0)
    direct = search_history_vector(capture, cue, **settings)
    batched, _ = search_history_vectors(capture, cue[None], **settings)
    assert direct == actual == batched[0]

    association = mixed.perception.associate_vectors(cue, codec_identity=codec.identity, top_k=5)
    assert [match.episode for match in association.matches] == [3, 1]
    assert [row["score"] is None for row in association.episode_scores] == [
        True,
        False,
        True,
        False,
        True,
    ]
    assert association.regional_scores.shape == (1, 5)
    assert torch.isneginf(association.regional_scores[0, [0, 2, 4]]).all()

    # Duplicate visual evidence must remain ambiguous even when its occurrences
    # are separated by ordinary data. Ordinary vector equality is irrelevant.
    assert mixed.observe(second, acquire=False) == 5
    tied = mixed.perception.recall_vector(cue)
    assert tied["status"] == "ambiguous" and tied["candidate"] == 3
    assert tied["episode"] is None and tied["margin"] == 0
    assert mixed.working.episode == 5  # intake selected it, recall refusal preserved it


def test_placement_scene_and_cooperative_search_with_nonvisual_rows(codec):
    image = picture(20, 80, 128)
    visibility = torch.ones_like(image, dtype=torch.bool)
    mind = create_visual_mind(codec, max_patterns=8, score_threshold=-1, margin_threshold=0)
    ordinary = torch.ones(codec.dim, dtype=torch.complex64)
    mind.memory.observe(ordinary)
    mind.observe(image, acquire=False)
    mind.memory.observe(ordinary)

    scene = mind.perception.query_scene(image, visibility)
    assert scene["status"] == "accepted" and scene["episode"] == 1
    assert scene["alignments"][0] is None and scene["alignments"][2] is None
    assert all(field["episode"] == 1 for field in scene["independent"])
    local = image[:, :, :80]
    local_visibility = torch.ones_like(local, dtype=torch.bool)
    batch = mind.perception.query_batch(local[None], local_visibility[None])[0]
    assert batch["policies"]["baseline"]["episode"] == 1
    assert batch["policies"]["baseline"]["regions"][0] == -1
    assert batch["policies"]["baseline"]["scores"][2] is None
    placements = mind.perception.query_placements(
        local[None], local_visibility[None], offsets=((0, 0),)
    )[0]
    response = placements["policies"]["baseline"]
    assert response["status"] == "accepted" and response["episode"] == 1
    assert placements["episode_offsets"] == [-1, 0, -1]
    assert placements["hypothesis_scores"][0][0] is None

    response = mind.perception.query_cooperative(local, local_visibility)
    assert response["status"] == "accepted" and response["episode"] == 1
    assert mind.working.episode == 1

    mind.perception.begin_scene_recall()
    result = mind.perception.observe_scene(image, visibility, max_fields=2)
    assert result["episode"] == 1 and result["alignments"][2] is None


def test_empty_nonvisual_search_and_stale_mixed_view_preserve_work(codec):
    image = picture(1)
    mask = torch.ones_like(image, dtype=torch.bool)
    mind = create_visual_mind(codec, max_patterns=8, score_threshold=-1, margin_threshold=0)
    ordinary = torch.ones(codec.dim, dtype=torch.complex64)
    mind.memory.observe(ordinary)
    mind.recall_episode(0)
    current = mind.working
    empty = mind.perception.recall_vector(ordinary)
    assert empty["status"] == "empty" and mind.working is current
    with pytest.raises(ValueError, match="visual percept"):
        mind.perception.render_working()
    with pytest.raises(ValueError, match="visual percept"):
        mind.perception.exchange_features(0, (1, 2), handles=(0, 1))
    mind.observe(image, acquire=False)
    search = mind.perception.search_query(image, mask)
    assert search.raw["episode"] == 1
    mind.memory.observe(ordinary)
    before = mind.working
    with pytest.raises(ValueError, match="current retained memory"):
        mind.perception.apply_query(search)
    assert mind.working is before
    with pytest.raises(ValueError, match="visual percept"):
        mind.perception.blend_working(0, 0.5)


def test_recurrence_ranking_excludes_ordinary_occurrences(codec):
    image = picture(21, 80, 128)
    mind = create_visual_mind(codec, max_patterns=64)
    mind.perception.enable_recurrence(
        RecurrenceConfig(max_arrangements=16, max_proposals=8, min_support=1)
    )
    ordinary = torch.ones(codec.dim, dtype=torch.complex64)
    mind.memory.observe(ordinary)
    mind.observe(image)
    mind.memory.observe(ordinary)
    mind.observe(image)
    mind.memory.observe(ordinary)
    result = mind.perception.associate_recurrence(image, limit=5)
    for name in ("pieces", "arrangements", "direct"):
        assert {match["episode"] for match in result[name]["scores"]} == {1, 3}
    aligned = associate_pieces_aligned(mind, image, phases=((0, 0),), diagnostics=True, limit=None)
    assert aligned["query"]["candidate_episodes"] == 2
    assert {match["episode"] for match in aligned["search"]["pieces"]["scores"]} == {1, 3}
    scores = aligned["phase_results"][0]["pieces"]["scores"]
    assert len(scores) == 5 and scores[::2] == [None, None, None]
