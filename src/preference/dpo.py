"""Direct preference optimisation (DPO).

We have pairs of texts and know which one is better. The goal is to make the better one more likely, compared with
the worse one, without letting the model drift too far from where it started. A frozen copy of the starting model
(the reference) keeps watch.

    gain(text) = log chance under the new model  -  log chance under the reference
    loss       = -log sigmoid( beta x (gain(better) - gain(worse)) )

beta sets how strictly the model has to stay close to the reference. A small beta gives it a long leash.
"""
import torch


def log_chance(model, ids, start, real):
    """Log chance of each continuation: the sum over its pieces. The first `start` pieces were given, so they do not count.

    ids: (texts, pieces). real: False where a shorter text was filled up.
    """
    scores = model(ids[:, :-1]).float().log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
    return (scores * real[:, 1:])[:, start - 1:].sum(1)


def dpo_loss(better, worse, better_ref, worse_ref, beta):
    """Each argument holds one log chance per pair. Returns the loss, and how often the better text gained more."""
    margin = (better - better_ref) - (worse - worse_ref)
    return -torch.nn.functional.logsigmoid(beta * margin).mean(), (margin > 0).float().mean()
