import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from grok.analyse import (
    fourier_basis,
    frequency_shares,
    keep_frequencies,
    key_frequencies,
    ring,
)
from grok.data import make_data
from grok.model import TinyTransformer
from grok.recipes import RECIPES, Recipe
from grok.train import train

P = 23


def test_data_is_clock_addition():
    tokens, labels, train_mask = make_data(P, 0.3, seed=0)
    assert ((tokens[:, 0] + tokens[:, 1]) % P == labels).all()
    assert (tokens[:, 2] == P).all()
    assert train_mask.sum() == int(0.3 * P * P)


def test_shuffled_labels_keep_the_same_answers_in_a_different_order():
    _, plain, _ = make_data(P, 0.3, seed=0)
    _, shuffled, _ = make_data(P, 0.3, seed=0, shuffle_labels=True)
    assert (plain.sort().values == shuffled.sort().values).all()
    assert (plain != shuffled).any()


def test_model_matches_textbook_attention():
    """The look-up shortcut must equal attention written the usual way."""
    torch.manual_seed(0)
    m = TinyTransformer(P, d_model=16, n_heads=2, d_mlp=8)
    tokens, _, _ = make_data(P, 0.3, seed=0)
    x = m.embed[tokens] + m.pos

    def heads(t):
        return t.reshape(len(tokens), 3, 2, 8).transpose(1, 2)

    q, k, v = heads(x @ m.query), heads(x @ m.key), heads(x @ m.value)
    mixed = ((q @ k.transpose(-1, -2) / 8**0.5).softmax(-1) @ v).transpose(1, 2)
    y = (x + mixed.reshape(len(tokens), 3, 16) @ m.attn_out)[:, -1]
    y = y + (y @ m.mlp_in + m.mlp_bias).relu() @ m.mlp_out + m.mlp_out_bias
    torch.testing.assert_close(m(tokens), y @ m.unembed)


def test_fourier_basis_is_orthonormal():
    b = fourier_basis(P)
    np.testing.assert_allclose(b @ b.T, np.eye(P), atol=1e-12)


@pytest.fixture
def two_tone():
    """An embedding built from frequencies 3 and 7 only."""
    basis = fourier_basis(P)[[5, 6, 13, 14]]
    return basis.T @ np.random.default_rng(0).normal(size=(4, 16))


def test_analysis_finds_the_frequencies_we_planted(two_tone):
    assert set(key_frequencies(two_tone)) == {3, 7}
    assert frequency_shares(two_tone).sum() == pytest.approx(1)


def test_keep_and_remove_split_the_embedding(two_tone):
    np.testing.assert_allclose(keep_frequencies(two_tone, [3, 7]), two_tone, atol=1e-12)
    assert np.abs(keep_frequencies(two_tone, [3, 7], invert=True)).max() < 1e-12


def test_ring_is_a_circle_for_a_perfect_embedding():
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(16, 2)))
    embed = fourier_basis(P)[[5, 6]].T @ q.T
    radius = np.linalg.norm(ring(embed, 3), axis=1)
    np.testing.assert_allclose(radius, radius[0])


def test_training_is_repeatable_and_memorises():
    r = Recipe("test", p=P, steps=300, d_model=32, d_mlp=64)
    _, one = train(r, seed=0, log=lambda s: None)
    _, two = train(r, seed=0, log=lambda s: None)
    np.testing.assert_array_equal(one["metrics"], two["metrics"])
    assert one["metrics"][-1, 3] == 1.0
    assert len(one["preds"]) == len(one["snap_steps"]) == len(one["embeds"])


def test_each_recipe_changes_one_setting():
    base = RECIPES["baseline"].__dict__
    for name, r in RECIPES.items():
        changed = [k for k, v in r.__dict__.items() if v != base[k] and k != "title"]
        assert len(changed) == (name != "baseline")


def test_published_recordings_match_their_index():
    data = Path(__file__).parent.parent / "docs" / "data"
    for run in json.loads((data / "index.json").read_text())["runs"]:
        p, snaps = run["config"]["p"], len(run["snap_steps"])
        blob = gzip.decompress(base64.b64decode(json.loads((data / run["file"]).read_text())))
        rings = len(run["ring_freqs"]) * p * 2
        assert len(blob) == p * p * (2 + snaps) + 4 * snaps * ((p - 1) // 2 + rings)
        # The last recorded predictions must give the accuracy we report.
        cells = np.frombuffer(blob, np.uint8, p * p * (2 + snaps)).reshape(-1, p * p)
        right = cells[-1] == cells[1]
        assert right[cells[0] == 0].mean() == pytest.approx(run["summary"]["test_acc"], abs=1e-6)
