"""A one-layer transformer, written out in full so every step can be read.

It follows the network in Nanda et al. (2023), "Progress measures for grokking
via mechanistic interpretability": one layer, no layer norm, ReLU, and separate
embedding and output matrices.
"""

import torch
import torch.nn.functional as F
from torch import nn


class TinyTransformer(nn.Module):
    def __init__(self, p: int, d_model: int = 128, n_heads: int = 4, d_mlp: int = 512):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        def weight(rows, cols, scale):
            return nn.Parameter(torch.randn(rows, cols) * scale)

        s = d_model**-0.5
        self.embed = weight(p + 1, d_model, s)  # one row per number, plus "="
        self.pos = weight(3, d_model, s)
        self.query = weight(d_model, d_model, s)
        self.key = weight(d_model, d_model, s)
        self.value = weight(d_model, d_model, s)
        self.attn_out = weight(d_model, d_model, s)
        self.mlp_in = weight(d_model, d_mlp, s)
        self.mlp_bias = nn.Parameter(torch.zeros(d_mlp))
        self.mlp_out = weight(d_mlp, d_model, s)
        self.mlp_out_bias = nn.Parameter(torch.zeros(d_model))
        self.unembed = weight(d_model, p, s)

    def forward(self, tokens: torch.Tensor, embed: torch.Tensor | None = None):
        """Return one score per possible answer.

        Pass embed to run the network with an edited embedding matrix. The
        analysis uses this to remove frequencies and see what breaks.
        """
        embed = self.embed if embed is None else embed
        # Before attention, a vector depends only on the token and its place. So
        # work out all 3 * (p + 1) of them once and look them up per question,
        # rather than repeating the same sums for every row.
        x = embed + self.pos[:, None]  # (3, p + 1, d_model)
        places = torch.arange(3) * embed.shape[0]

        def look_up(table, ids):  # (3, p + 1, d) -> (batch, places, heads, d_head)
            found = F.embedding(ids, table.flatten(0, 1))
            return found.unflatten(-1, (self.n_heads, self.d_head))

        # Attention. Only the "=" place is read out, so only it asks a query.
        ids = tokens + places
        q = look_up(x @ self.query, ids[:, 2:])
        k = look_up(x @ self.key, ids)
        v = look_up(x @ self.value, ids)
        scores = (q * k).sum(-1, keepdim=True) / self.d_head**0.5
        mixed = (scores.softmax(dim=1) * v).sum(1).flatten(1)
        x = F.embedding(ids[:, 2], x.flatten(0, 1)) + mixed @ self.attn_out

        # MLP, added back onto the running total.
        x = x + (x @ self.mlp_in + self.mlp_bias).relu() @ self.mlp_out + self.mlp_out_bias
        return x @ self.unembed
