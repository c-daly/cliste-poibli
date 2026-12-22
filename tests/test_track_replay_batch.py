import torch

from cliste.native.action_effects import ActionEffects
from cliste.codecs.track_pairs import TrackPairs


def test_batch_preserves_individual_evidence_and_earlier_prefix():
    codec = TrackPairs(ActionEffects(()).frequencies)
    states = codec.state(torch.tensor([[0.0, 0.0], [0.21, -0.4]]))
    actions = codec.action(torch.tensor([[0.11, 0.22], [0.22, 0.11]]))
    effects = codec.translation(torch.tensor([[0.10, 0.0], [-0.10, 0.0]]))
    pairs = codec.pair(states, actions)
    records = torch.stack(
        (
            codec.with_effect(pairs[0], effects[0]),
            pairs[1],
            codec.with_effect(pairs[0], effects[1]),
            codec.with_effect(pairs[1], effects[1]),
        )
    )
    attempts, hits = codec.evidence_masks(records, states=states, actions=actions, effects=effects)
    for i in range(2):
        for length in (0, 2, 4):
            one, matching = codec.evidence(
                records[:length], state=states[i], action=actions[i], effect=effects[i]
            )
            assert torch.equal(attempts[i, :length].nonzero().flatten(), one)
            assert torch.equal(hits[i, :length].nonzero().flatten(), matching)
    assert attempts.sum(1).tolist() == [2, 1]
    assert hits.sum(1).tolist() == [1, 1]
