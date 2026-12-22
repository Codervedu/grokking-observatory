"""Train one recipe and record what the network looks like along the way.

    python -m grok.train baseline
    python -m grok.train baseline --seed 1
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import make_data
from .model import TinyTransformer
from .recipes import RECIPES, Recipe


def loss_fn(logits, labels):
    # In 32-bit floats a very confident softmax rounds to exactly 1 and the
    # gradient turns to noise. 64-bit keeps the memorised phase stable.
    return F.cross_entropy(logits.double(), labels)


def is_snapshot(step: int, total: int) -> bool:
    """Dense at the start, where memorising happens, then every 100 steps."""
    return step % 100 == 0 or (step <= 300 and step % 20 == 0) or step == total


def train(r: Recipe, seed: int, log=print):
    # Once the training loss is tiny, so are the gradients. CPUs handle numbers
    # that close to zero very slowly, so round them down to zero.
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    tokens, labels, train_mask = make_data(r.p, r.train_frac, seed, r.shuffle_labels)
    model = TinyTransformer(r.p, r.d_model, r.n_heads, r.d_mlp)
    opt = torch.optim.AdamW(
        model.parameters(), lr=r.lr, betas=(0.9, 0.98), weight_decay=r.weight_decay
    )
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    x_train, y_train = tokens[train_mask], labels[train_mask]

    metrics, snap_steps, embeds, preds = [], [], [], []
    start = time.time()
    for step in range(r.steps + 1):
        # Measure first, so step 0 is the untrained network.
        if step % 10 == 0 or step == r.steps:
            with torch.no_grad():
                logits = model(tokens)
                guess = logits.argmax(-1)
                right = guess == labels
                norm = sum(w.square().sum() for w in model.parameters()).sqrt()
                row = [
                    step,
                    loss_fn(logits[train_mask], y_train).item(),
                    loss_fn(logits[~train_mask], labels[~train_mask]).item(),
                    right[train_mask].double().mean().item(),
                    right[~train_mask].double().mean().item(),
                    norm.item(),
                ]
            metrics.append(row)
            if is_snapshot(step, r.steps):
                snap_steps.append(step)
                embeds.append(model.embed[: r.p].detach().numpy().copy())
                preds.append(guess.numpy().astype(np.uint8))
            if step % 1000 == 0:
                log(
                    f"step {step:6d}  train acc {row[3]:6.1%}  test acc {row[4]:6.1%}"
                    f"  test loss {row[2]:8.4f}  weights {row[5]:5.1f}"
                    f"  {time.time() - start:5.0f}s"
                )
        if step == r.steps:
            break
        opt.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        opt.step()
        warmup.step()

    record = dict(
        metrics=np.array(metrics),
        snap_steps=np.array(snap_steps),
        embeds=np.stack(embeds),
        preds=np.stack(preds),
        labels=labels.numpy().astype(np.uint8),
        train_mask=train_mask.numpy(),
    )
    return model, record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipe", choices=RECIPES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, help="override the recipe's step count")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--threads", type=int, help="CPU threads to use")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    r = RECIPES[args.recipe]
    if args.steps:
        r = Recipe(**{**asdict(r), "steps": args.steps})
    model, record = train(r, args.seed)

    folder = args.out / f"{args.recipe}-seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "record.npz", **record)
    torch.save(model.state_dict(), folder / "model.pt")
    config = {**asdict(r), "recipe": args.recipe, "seed": args.seed}
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    print(f"saved to {folder}")


if __name__ == "__main__":
    main()
