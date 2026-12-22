"""The gallery. Each recipe changes one thing about the baseline."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Recipe:
    title: str
    p: int = 113
    train_frac: float = 0.3
    weight_decay: float = 1.0
    shuffle_labels: bool = False
    lr: float = 1e-3
    steps: int = 15_000
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512


BASE = Recipe("The baseline")

RECIPES = {
    "baseline": BASE,
    "no-decay": replace(BASE, title="No weight decay", weight_decay=0.0),
    "gentle-decay": replace(BASE, title="A third of the weight decay", weight_decay=0.3),
    "less-data": replace(BASE, title="Less data", train_frac=0.2),
    "more-data": replace(BASE, title="More data", train_frac=0.6),
    "no-rule": replace(BASE, title="Random answers", shuffle_labels=True),
}
