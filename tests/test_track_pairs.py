import torch

from cliste.native.action_effects import ActionEffects
from cliste.codecs.track_pairs import TrackPairs


def test_later_consequences_revise_support_and_missing_feedback_contributes_no_vote():
    codec = TrackPairs(ActionEffects(()).frequencies)
    state = codec.state(torch.tensor([0.15, -0.38]))
    action = codec.action(torch.tensor([0.11, 0.22]))
    pair = codec.pair(state, action)
    goal = codec.translation(torch.tensor([0.1, 0.0]))
    contrary = codec.translation(torch.tensor([-0.1, 0.0]))
    events = torch.stack((codec.with_effect(pair, goal), pair, codec.with_effect(pair, contrary)))
    before, hit_before = codec.evidence(events[:2], state=state, action=action, effect=goal)
    after, hit_after = codec.evidence(events, state=state, action=action, effect=goal)
    assert before.tolist() == hit_before.tolist() == hit_after.tolist() == [0]
    assert after.tolist() == [0, 2]
    assert codec.matches(events, state=state).tolist() == [0, 1, 2]
    exchanged = codec.action(torch.tensor([0.22, 0.11]))
    assert codec.matches(events, action=exchanged).numel() == 0


def test_displacement_selects_decoded_tracks_or_withholds_an_unsupported_action():
    codec = TrackPairs(ActionEffects(()).frequencies)
    levels = torch.tensor([-0.22, -0.11, 0.0, 0.11, 0.22], dtype=torch.float64)
    state = codec.state(levels.new_tensor([0.11, 0.0]))
    goals = codec.translation(levels.new_tensor([[0.05, 0], [0.10, 0]]))
    tracks = levels.new_tensor([[0.0, 0.11], [0.22, 0.11]])
    records = codec.with_effect(codec.pair(state.expand_as(goals), codec.action(tracks)), goals)
    for i, goal in enumerate(goals):
        answer = codec.recall_tracks(records, state=state, effect=goal, levels=levels)
        assert answer["tracks"] == tracks[i].tolist()
    for bank in (records * (codec.slots != 1), records * (codec.slots != 2)):
        assert codec.recall_tracks(bank, state=state, effect=goals[0], levels=levels) is None
    assert (
        codec.recall_tracks(
            records, state=state, effect=codec.translation(levels.new_tensor([1, 0])), levels=levels
        )
        is None
    )
