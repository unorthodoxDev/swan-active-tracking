"""Follow-up control. Spend the adaptive loop's probe budget on fitting.

Keep the same base batches and train/dev seeds. The fixed policy gets the
two extra probe batches as training data. Evaluate both frozen approaches
on new, paired episodes. This does not equalize optimization cost.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from policy import Policy, train
from run import (BATCH, ROUNDS, DEV, SEEDS, TEST, accepted, bootstrap, fingerprint,
                 generate, merge, metrics)


def fit_control(seed):
    dev = generate(seed * 1000 + 50, DEV)
    parts, history = [], []
    incumbent = score = None
    for r in range(ROUNDS):
        if r:
            parts.append(generate(seed * 1000 + 20 + r, 1200))
        parts.append(generate(seed * 1000 + r, BATCH))
        batch = merge(parts)
        candidate = train(batch, seed * 1000 + r * 10)
        proposed = metrics(candidate.act(dev))
        take = accepted(proposed, score)
        history.append(dict(round=r+1, rows=len(batch), accepted=take,
                            dev=proposed, digest=fingerprint(batch)))
        if take:
            incumbent, score = candidate, proposed
    return incumbent, history


def run(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = {"history": {}, "seeds": [], "pooled": {}}
    pairs = {"test": ([], []), "shift": ([], [])}
    for seed in SEEDS:
        adaptive = Policy.load(folder / f"adaptive-{seed}.pt")
        control, report["history"][seed] = fit_control(seed)
        for split, (a, b) in pairs.items():
            shifted = split == "shift"
            test = generate(1000 * seed + 200 + int(shifted), TEST, shift=shifted)
            a.append(adaptive.act(test))
            b.append(control.act(test))
            report["seeds"].append(dict(seed=seed, split=split, digest=fingerprint(test),
                                        adaptive=metrics(a[-1]), control=metrics(b[-1])))
    for split, (a, b) in pairs.items():
        report["pooled"][split] = dict(adaptive=metrics(np.vstack(a)),
                                       control=metrics(np.vstack(b)),
                                       adaptive_minus_control=bootstrap(a, b))
    (folder / "budget.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["pooled"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduction"))
    run(parser.parse_args().out)
