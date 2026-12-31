import copy
import math

import pytest
import torch

from preference.dpo import dpo_loss, log_chance
from preference.model import GPT
from preference.pairs import make_pairs, write
from preference.rule import HAPPY, NOT_ON_THE_LIST, cheerfulness, other_happy_words
from preference.train import chances, repeated, variety


def tiny():
    torch.manual_seed(0)
    return GPT(12, 32, 2, 2, 64)


def test_rule():
    assert cheerfulness("They laughed and hugged. She was HAPPY.") == 3
    assert cheerfulness("He cried because he was sad and alone.") == -3
    assert cheerfulness("happy happy happy") == 1 and cheerfulness("The cat sat.") == 0


def test_words_the_rule_does_not_know():
    assert not HAPPY & NOT_ON_THE_LIST
    assert cheerfulness("What a great and sunny day!") == 0 and other_happy_words("What a great and sunny day!") == 2


def test_repetition_and_variety():
    assert repeated([1, 2, 3, 4, 5, 6]) == 0 and repeated([7] * 13) == pytest.approx(0.9)  # ten groups, all the same
    assert variety([[1, 2, 3, 4], [5, 6, 7, 8]]) == 1 and variety([[1, 2, 3, 4]] * 2) == 0.5


def test_scoring_in_batches_changes_nothing():
    model, ids = GPT(12, 64, 2, 2, 64).eval(), torch.randint(12, (70, 40))
    assert torch.allclose(chances(model, ids), log_chance(model, ids, 24, torch.ones_like(ids)), atol=1e-4)


def test_loss_by_hand():
    t = torch.tensor
    loss, right = dpo_loss(t([-10.0]), t([-12.0]), t([-11.0]), t([-11.5]), 0.5)  # gains: +1.0 and -0.5, so the margin is 1.5
    assert loss.item() == pytest.approx(-math.log(1 / (1 + math.exp(-0.75)))) and right == 1


def test_before_training_the_loss_is_log_2():
    x = torch.tensor([-5.0, -7.0])
    assert dpo_loss(x, x - 3, x, x - 3, 0.1)[0].item() == pytest.approx(math.log(2))  # new model = reference, so no preference yet


def test_log_chance_counts_only_the_continuation():
    model, ids = tiny().eval(), torch.randint(12, (2, 9))
    p, real = model(ids).log_softmax(-1), torch.ones_like(ids)
    by_hand = sum(p[0, i - 1, ids[0, i]] for i in range(4, 9))
    assert torch.allclose(log_chance(model, ids, 4, real)[0], by_hand, atol=1e-5)
    real[0, 7:] = 0  # the last two pieces are filler
    assert torch.allclose(log_chance(model, ids, 4, real)[0], sum(p[0, i - 1, ids[0, i]] for i in range(4, 7)), atol=1e-5)


def test_learns_a_preference_and_a_strict_beta_moves_less():
    """Preference: the last piece should be 5, not 6. The reference must not change."""
    base, start = tiny(), torch.randint(0, 5, (32, 4))
    better, worse = (torch.cat((start, torch.full((32, 1), k)), 1) for k in (5, 6))
    real, moved = torch.ones_like(better), {}
    before = [p.clone() for p in base.parameters()]
    for beta in (0.1, 5.0):
        model = copy.deepcopy(base)
        step = torch.optim.Adam(model.parameters(), 1e-3)
        with torch.no_grad():
            refs = log_chance(base, better, 4, real), log_chance(base, worse, 4, real)
        for _ in range(60):
            now = log_chance(model, better, 4, real), log_chance(model, worse, 4, real)
            loss, right = dpo_loss(*now, *refs, beta)
            step.zero_grad()
            loss.backward()
            step.step()
        assert right == 1
        moved[beta] = ((now[0] - refs[0]) - (now[1] - refs[1])).mean().item()
    assert moved[0.1] > moved[5.0] > 0
    assert all(torch.equal(a, b) for a, b in zip(before, base.parameters()))


def test_pairs_put_the_more_cheerful_text_first():
    class Words:
        names = ["the", "happy", "sad", "cat", "smiled", "cried", "a", "dog", "hugged", "ran", "sun", "sat"]

        def decode(self, ids):
            return " ".join(self.names[i] for i in ids)
    model, rng = tiny(), torch.Generator().manual_seed(0)
    better, worse = make_pairs(model, Words(), torch.randint(12, (40, 3)), 12, rng)
    points = [[cheerfulness(Words().decode(r[3:].tolist())) for r in x] for x in (better, worse)]
    assert all(b - w >= 2 for b, w in zip(*points)) and torch.equal(better[:, :3], worse[:, :3])


def test_writing_is_repeatable():
    model, starts = tiny(), torch.randint(12, (3, 4))
    a, b = (write(model, starts, 10, torch.Generator().manual_seed(7)) for _ in range(2))
    assert torch.equal(a, b) and a.shape == (3, 14) and torch.equal(a[:, :4], starts)
