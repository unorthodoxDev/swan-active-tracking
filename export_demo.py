"""Export four illustrative decisions and aggregate results for the static demo."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from policy import Policy, choose, predict, second_state
from run import TEST, generate, swan
from scenes import ASK, STOP


def export(folder, path):
    torch.set_num_threads(1)
    policy = Policy.load(folder / "adaptive-11.pt")
    choices = {}
    for split in ("test", "shift"):
        batch = generate(11100 + int(split == "shift"), TEST, shift=split == "shift")
        iou = swan(batch)
        first = policy.decide(batch.x)
        final = first.copy()
        ask = first == ASK
        final[ask] = choose(predict(policy.second, second_state(batch.x[ask], batch.cue[ask])))
        score = policy.act(batch)
        # Use the first example that fits each description with enough space
        # between the cup centers to draw separate icons on a small screen.
        a, b, left, right, elapsed, _ = batch.raw.T
        visible = (abs(a-b) > .11) & (right-left > .11)
        yes = final == batch.truth
        if split == "test":
            masks = {
                "crossing": (batch.group == 1) & ask & yes & (batch.cue == final)
                            & (iou != final) & (iou != STOP),
                "uncertain": (batch.group == 2) & (final == STOP) & ask & (batch.cue == -1),
                "easy": (batch.group == 0) & yes & ~ask & (iou == final),
            }
        else:
            masks = {"mistake": ask & ~yes & (final == batch.cue) & (final != STOP)}
        for name, mask in masks.items():
            i = int(np.flatnonzero(visible & mask)[0])
            choices[name] = dict(split=split, seed=11, index=i,
                                 centers=[round(float(v[i]), 4) for v in [a,b,left,right]],
                                 elapsed=int(elapsed[i]), original=int(iou[i]),
                                 query=bool(ask[i]), cue=int(batch.cue[i]),
                                 answer=int(final[i]), truth=int(batch.truth[i]),
                                 reward=float(score[i, 0]))
    study = json.loads((folder / "summary.json").read_text())
    budget = json.loads((folder / "budget.json").read_text())
    payload = dict(cases=choices, results=study, budget=budget["pooled"])
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--from-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    export(args.from_dir, args.path)
