"""Look inside a trained network: which frequencies does it use, and does it need them?

    python -m grok.analyse runs/baseline-seed0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import make_data
from .model import TinyTransformer


def fourier_basis(p: int) -> np.ndarray:
    """Orthonormal rows: a constant, then cos and sin of frequencies 1..(p-1)/2.

    Any column of numbers indexed by 0..p-1 is a mix of these waves, in the same
    way that any sound is a mix of pure tones. p must be odd.
    """
    n = np.arange(p)
    rows = [np.full(p, p**-0.5)]
    for k in range(1, p // 2 + 1):
        angle = 2 * np.pi * k * n / p
        rows += [np.cos(angle) * (2 / p) ** 0.5, np.sin(angle) * (2 / p) ** 0.5]
    return np.stack(rows)


def frequency_shares(embed: np.ndarray) -> np.ndarray:
    """Share of the embedding's energy at each frequency 1..(p-1)/2. Sums to 1.

    The constant part is left out: it is the same for every number, so it cannot
    help to tell them apart.
    """
    energy = np.square(fourier_basis(len(embed)) @ embed).sum(1)[1:]
    per_freq = energy.reshape(-1, 2).sum(1)
    return per_freq / per_freq.sum()


def key_frequencies(embed: np.ndarray, times_even_share: float = 3.0) -> list[int]:
    """Frequencies holding at least 3 times an even split, strongest first."""
    shares = frequency_shares(embed)
    order = np.argsort(-shares)
    return [int(i) + 1 for i in order if shares[i] >= times_even_share / len(shares)]


def ring(embed: np.ndarray, k: int) -> np.ndarray:
    """Project every number's vector onto the plane where frequency k lives.

    Returns (p, 2). If the network has learned frequency k, the points form a
    circle on which stepping by one number always turns by the same angle.
    """
    p = len(embed)
    basis = fourier_basis(p)[[2 * k - 1, 2 * k]]
    directions = basis @ embed  # (2, d_model)
    q, r = np.linalg.qr(directions.T)
    return embed @ (q * np.sign(np.diag(r)))


def keep_frequencies(embed: np.ndarray, keep: list[int], invert=False) -> np.ndarray:
    """Copy of the embedding with only some frequencies (or all but those)."""
    basis = fourier_basis(len(embed))
    mask = np.zeros(len(basis), dtype=bool)
    for k in keep:
        mask[[2 * k - 1, 2 * k]] = True
    if invert:
        mask = ~mask
    mask[0] = True  # always keep the constant part
    return (basis[mask].T @ (basis[mask] @ embed)).astype(embed.dtype)


def accuracy(model, embed, tokens, labels, mask) -> float:
    """Accuracy with the number rows of the embedding swapped for `embed`."""
    full = model.embed.detach().clone()
    full[: len(embed)] = torch.from_numpy(embed)
    with torch.no_grad():
        guess = model(tokens[mask], full).argmax(-1)
    return (guess == labels[mask]).double().mean().item()


def first_step(metrics: np.ndarray, column: int, level: float = 0.99):
    hits = np.flatnonzero(metrics[:, column] >= level)
    return int(metrics[hits[0], 0]) if len(hits) else None


def analyse(folder: Path) -> dict:
    cfg = json.loads((folder / "config.json").read_text())
    rec = np.load(folder / "record.npz")
    model = TinyTransformer(cfg["p"], cfg["d_model"], cfg["n_heads"], cfg["d_mlp"])
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    tokens, labels, train = make_data(
        cfg["p"], cfg["train_frac"], cfg["seed"], cfg["shuffle_labels"]
    )
    embed = rec["embeds"][-1]
    keys = key_frequencies(embed)
    shares = frequency_shares(embed)

    # The control for the ablation: remove the same number of other frequencies.
    rng = np.random.default_rng(0)
    others = [k for k in range(1, cfg["p"] // 2 + 1) if k not in keys]
    drops = [
        accuracy(
            model,
            keep_frequencies(
                embed, rng.choice(others, min(len(keys), len(others)), False).tolist(), True
            ),
            tokens, labels, ~train,
        )
        for _ in range(20)
    ]
    m = rec["metrics"]
    return dict(
        recipe=cfg["recipe"],
        seed=cfg["seed"],
        memorised_at=first_step(m, 3),
        generalised_at=first_step(m, 4),
        train_acc=float(m[-1, 3]),
        test_acc=float(m[-1, 4]),
        weight_norm=float(m[-1, 5]),
        key_frequencies=keys,
        key_share=float(sum(shares[k - 1] for k in keys)),
        test_acc_only_keys=accuracy(model, keep_frequencies(embed, keys), tokens, labels, ~train),
        test_acc_without_keys=accuracy(
            model, keep_frequencies(embed, keys, True), tokens, labels, ~train
        ),
        test_acc_without_random_others=float(np.mean(drops)),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    for folder in ap.parse_args().folders:
        print(json.dumps(analyse(folder), indent=2))


if __name__ == "__main__":
    main()
