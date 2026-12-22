"""Turn recorded runs into the small files the web page plays back.

    python -m grok.export runs/*-seed0
    python -m grok.export runs/*-seed0 --also-summarise runs/baseline-seed1

For each run it writes docs/data/<recipe>.json, and docs/data/index.json describes
them all. A run's file holds one string: base64 of gzip of these bytes, back to
back, for S snapshots. (Text, because some web hosts refuse to serve binary files.)

    training mask   uint8    p*p
    answers         uint8    p*p
    predictions     uint8    S, p*p
    spectrum        float32  S, (p-1)/2     share of energy at each frequency
    rings           float32  S, R, p, 2     every number, on R frequency planes
"""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from .analyse import analyse, frequency_shares, ring
from .recipes import RECIPES

RINGS = 4


def export(folder: Path, out: Path) -> dict:
    cfg = json.loads((folder / "config.json").read_text())
    rec = np.load(folder / "record.npz")
    summary = analyse(folder)
    embeds = rec["embeds"]

    # The planes are chosen by looking at the end of the run, then followed
    # through the whole of it. A run that found no key frequencies still gets
    # its strongest ones, so that you can see they never become rings.
    shares = np.stack([frequency_shares(e) for e in embeds])
    ring_freqs = [int(i) + 1 for i in np.argsort(-shares[-1])[:RINGS]]
    rings = np.stack([[ring(e, k) for k in ring_freqs] for e in embeds])

    blob = b"".join(
        [
            rec["train_mask"].astype(np.uint8).tobytes(),
            rec["labels"].tobytes(),
            rec["preds"].tobytes(),
            shares.astype("<f4").tobytes(),
            rings.astype("<f4").tobytes(),
        ]
    )
    name = f"{cfg['recipe']}.json"
    packed = base64.b64encode(gzip.compress(blob, 9, mtime=0)).decode()
    (out / name).write_text(json.dumps(packed))

    m = rec["metrics"]
    return dict(
        id=cfg["recipe"],
        title=cfg["title"],
        file=name,
        config={k: cfg[k] for k in ("p", "train_frac", "weight_decay", "shuffle_labels", "steps", "seed")},
        summary=summary,
        snap_steps=rec["snap_steps"].tolist(),
        ring_freqs=ring_freqs,
        curve=dict(
            step=m[:, 0].astype(int).tolist(),
            train_loss=[float(f"{x:.3g}") for x in m[:, 1]],
            test_loss=[float(f"{x:.3g}") for x in m[:, 2]],
            train_acc=m[:, 3].round(4).tolist(),
            test_acc=m[:, 4].round(4).tolist(),
            weights=m[:, 5].round(2).tolist(),
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--also-summarise", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=Path("docs/data"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    order = list(RECIPES)
    runs = sorted((export(f, args.out) for f in args.folders), key=lambda r: order.index(r["id"]))
    index = dict(runs=runs, repeats=[analyse(f) for f in args.also_summarise])
    (args.out / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    for f in sorted(args.out.iterdir()):
        print(f"{f.name:24s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
