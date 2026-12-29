"""Exercise the same critic across ordinary vector evidence and delayed feedback."""

from hashlib import sha256

import pytest
import torch

from cliste.core.credit import Advice, Critic, Decision, appraise, grade, practice, ranked
from cliste.core.tensors import content_digest


def scene(seed=19):
    return torch.randn(
        4, 2048, generator=torch.Generator().manual_seed(seed), dtype=torch.complex64
    )


def test_opaque_seeded_prior_reads_only_ordered_states():
    a, b, c, d = scene()
    critic = Critic(647)
    seen = set()
    for evidence in ((a, b, c), (a, c, b), (a, b, c, d), (b, a, c)):
        key = tuple(content_digest(t) for t in evidence)
        for seed in range(647, 655):
            bit = sha256(repr((seed, key)).encode()).digest()[0] & 1
            expected = 1 if bit else -10
            assert Critic(seed).judge(evidence) == (key, expected)
            seen.add(expected)
    assert seen == {1, -10}
    assert critic.preference == {}
    assert critic.judge((a, b, c)) == critic.judge((a.clone(), b, c))
    with pytest.raises(ValueError):
        critic.judge([])


@pytest.mark.parametrize("reply", [1, -10])
@pytest.mark.parametrize("attained", [True, False])
def test_the_teacher_rewards_an_accurate_warning_or_endorsement(reply, attained):
    critic = Critic(647)
    evidence = tuple(scene())
    key = critic.judge(evidence).evidence
    decision = Decision(key, reply)
    reward = grade(reply, attained)
    assert reward == (1 if (reply == 1) == attained else -1)
    critic.learn(decision, reward)
    assert critic.preference[key] == (1 if attained else -1)
    assert critic.judge(evidence).reply == (1 if attained else -10)
    # The actor experienced the original reply even if it was wrong.
    assert appraise(evidence, [(reply, reward)], seed=647) == Advice(1 if attained else -10, reply)


def test_delayed_credit_uses_the_committed_reply_and_stays_local():
    here, parent, child, primitive = scene()
    critic = Critic(29)
    pending = critic.judge((here, parent, child))
    action = critic.judge((here, child, primitive))
    critic.learn(action, grade(action.reply, True))
    assert critic.judge((here, parent, child)) == pending
    # Two answers were committed before the parent was scored.
    reward = grade(pending.reply, False)
    critic.learn(pending, reward)
    critic.learn(pending, reward)
    assert critic.preference[pending.evidence] == -2
    assert critic.judge((here, child, primitive)).reply == 1
    assert critic.judge((here, parent, child)).reply == -10
    assert critic.judge((here, parent, primitive)).evidence not in critic.preference


def test_actor_gets_only_the_reply_while_the_teacher_corrects_the_critic():
    evidence = tuple(scene())
    cold = appraise(evidence, [], seed=3)
    pending = appraise(evidence, [(cold.reply, None)], seed=3)
    assert pending.reply == cold.reply and pending.value == cold.reply
    entries = [(1, -1), (1, -1), (-10, -1)]
    advice = appraise(evidence, entries, seed=3)
    assert advice == Advice(-10, -10)
    # Same prior judgments and opposite oracle grades. Only the critic changes.
    reversed_grades = appraise(evidence, [(1, 1), (1, 1), (-10, 1)], seed=3)
    assert reversed_grades == Advice(1, -10)
    assert appraise(evidence, [(-10, 1), (1, -1), (1, -1)], seed=3) == Advice(-10, -8)
    assert practice(12, -10) == -10
    assert practice(-10, 1) == -9
    # Choice reads the actor's values, with no access to teacher grades.
    assert ranked([Advice(1, 0), Advice(-10, 9)], lambda a: a.value, seed=4)[0] == Advice(-10, 9)
    cold = list(range(10))
    assert ranked(cold, lambda _: 0, seed=21) == ranked(cold, lambda _: 0, seed=21)
    assert ranked(cold, lambda _: 0, seed=21) != ranked(cold, lambda _: 0, seed=7)


def test_frozen_oracle_free_replies_after_training_on_both_classes():
    # Exact repeated evidence. Construct the answer table before asking anything.
    bank = [tuple(scene(s)) for s in range(32)]
    answers = [(i % 2) == 0 for i in range(len(bank))]
    critic = Critic(647)
    initial = [critic.judge(x) for x in bank]
    cold = sum((d.reply == 1) == label for d, label in zip(initial, answers, strict=True))
    assert 0 < cold < len(bank)
    for decision, attained in zip(initial, answers, strict=True):
        critic.learn(decision, grade(decision.reply, attained))
    saved = critic.preference.copy()
    blind = [critic.judge(x) for x in reversed(bank)]
    assert [vote.reply == 1 for vote in blind] == list(reversed(answers))
    assert critic.preference == saved
    # Reversing only the grades must reverse the answers.
    control = Critic(647)
    for decision, attained in zip(initial, answers, strict=True):
        control.learn(decision, grade(decision.reply, not attained))
    assert [control.judge(x).reply == 1 for x in bank] == [not b for b in answers]


def test_rejects_actor_reply_as_grade():
    critic = Critic(1)
    decision = critic.judge(tuple(scene()))
    for bad in (-10, 0, True, None):
        with pytest.raises(ValueError):
            critic.learn(decision, bad)
    assert not critic.preference
    with pytest.raises(ValueError):
        grade(1, None)
