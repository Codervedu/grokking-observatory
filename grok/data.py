"""The whole dataset: every sum a + b on a clock with p hours."""

import torch


def make_data(p: int, train_frac: float, seed: int, shuffle_labels: bool = False):
    """Return all p*p questions, their answers and a mask of the training ones.

    Row a*p + b holds the question "a + b = ?". The network sees three tokens:
    a, b and an "=" sign, which is token number p.

    With shuffle_labels the answers are dealt out at random, so there is no rule
    left to find. It is the control: a network can only memorise it.
    """
    g = torch.Generator().manual_seed(seed)
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    tokens = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    labels = (a + b) % p
    if shuffle_labels:
        labels = labels[torch.randperm(p * p, generator=g)]

    train = torch.zeros(p * p, dtype=torch.bool)
    train[torch.randperm(p * p, generator=g)[: int(train_frac * p * p)]] = True
    return tokens, labels, train
