"""Reproduce one study on CPU. No model downloads, APIs or personal data."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import numpy as np
import torch
from scenes import (BASE, GROUPS, EpisodeBatch, STOP, generate, swan,
                    motion, outcomes, heuristic)
from policy import Policy, train

SEEDS = (11, 29, 47)
ROUNDS = 3
BATCH = 1800
DEV = 2400
TEST = 4000
N_BOOT = 2000


def metrics(m):
    reward, answer, wrong, query = m.T
    return dict(episodes=len(m), answers=int(answer.sum()), errors=int(wrong.sum()),
                requests=int(query.sum()), mean_return=float(reward.mean()),
                coverage=float(answer.mean()), query_rate=float(query.mean()),
                error_per_answer=float(wrong.sum() / answer.sum()) if answer.sum() else None)


def tune(dev):
    # Lock controls on the validation partition, never tune on final scores.
    grid = [(m, q) for m in (0, .1, .2, .3, .4, .5, .6, .75, 1., 2.)
            for q in (-1., -.5, 0., .5, 1.)]
    return max(grid, key=lambda h: heuristic(dev, *h)[:, 0].mean())


def feedback(policy, probe):
    # More simulations of groups where the incumbent made wrong decisions.
    # Use errors per episode, not error conditional on answering. Keep a
    # 50% base mixture to avoid dropping easy cases from the next round.
    errors = policy.act(probe)[:, 2]
    rates = np.array([errors[probe.group == g].mean() for g in range(3)]) + .01
    return .5 * np.asarray(BASE) + .5 * rates / rates.sum()


def merge(parts):
    return EpisodeBatch(*(np.concatenate([getattr(p, k) for p in parts])
                          for k in EpisodeBatch.__annotations__))


def fingerprint(batch):
    return hashlib.sha256(b"".join(getattr(batch, k).tobytes()
                                  for k in EpisodeBatch.__annotations__)).hexdigest()


def accepted(candidate, incumbent):
    if incumbent is None:
        return True
    return (candidate["mean_return"] >= incumbent["mean_return"] + .005
            and candidate["coverage"] >= incumbent["coverage"] - .02)


def fit_loop(seed, dev, adaptive):
    parts, history = [], []
    policy = score = None
    for r in range(ROUNDS):
        mix = BASE
        if r > 0 and adaptive:
            probe = generate(seed * 1000 + 20 + r, 1200)
            mix = feedback(policy, probe)
        batch = generate(seed * 1000 + r, BATCH, mix)
        parts.append(batch)
        proposal = train(merge(parts), seed * 1000 + r * 10)
        candidate = metrics(proposal.act(dev))
        take = accepted(candidate, score)
        history.append(dict(seed=seed, adaptive=adaptive, round=r + 1, mixture=list(mix),
                            train_hash=fingerprint(batch), dev=candidate, accepted=take))
        if take:
            policy, score = proposal, candidate
    return policy, history


def bootstrap(a, b):
    # Pair within each independent run. The interval conditions on the three
    # fitted policies. The separate seed scores show retraining variability.
    rng = np.random.default_rng(777)
    diffs = [(x[:, 0] - y[:, 0]) for x, y in zip(a, b)]
    samples = np.zeros(N_BOOT)
    for d in diffs:
        for i in range(0, N_BOOT, 100):
            samples[i:i + 100] += rng.choice(d, (100, len(d))).mean(axis=1) / len(diffs)
    return dict(delta=float(np.mean(diffs)),
                ci95=np.quantile(samples, [.025, .975]).tolist())


def evaluate(batch, adaptive, fixed, h):
    ids, moving = swan(batch), motion(batch)
    empty = np.full(len(batch), STOP)
    return {
        "swan_iou": outcomes(batch, ids, ids),
        "motion": outcomes(batch, moving, moving),
        "abstain": outcomes(batch, empty, empty),
        "tuned_rule": heuristic(batch, *h),
        "fixed_mix": fixed.act(batch),
        "adaptive_no_query": adaptive.act(batch, allow_query=False),
        "adaptive": adaptive.act(batch),
    }


def run(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder.mkdir(exist_ok=True, parents=True)
    log, splits, rows, data = [], [], [], {}
    for seed in SEEDS:
        dev = generate(1000 * seed + 50, DEV)
        h = tune(dev)
        fixed, fixed_log = fit_loop(seed, dev, False)
        adaptive, adaptive_log = fit_loop(seed, dev, True)
        log.extend(fixed_log + adaptive_log)
        for name, p in (("fixed", fixed), ("adaptive", adaptive)):
            path = folder / f"{name}-{seed}.pt"
            p.save(path)
            loaded = Policy.load(path)
            np.testing.assert_array_equal(p.act(dev), loaded.act(dev))
        for split in ("test", "shift"):
            # Never used to gate, sample, calibrate or select a checkpoint.
            batch = generate(seed * 1000 + (100 if split == "test" else 101),
                             TEST, shift=split == "shift")
            splits.append(dict(seed=seed, split=split, digest=fingerprint(batch),
                               dev_digest=fingerprint(dev), rule=h))
            measured = evaluate(batch, adaptive, fixed, h)
            for name, m in measured.items():
                data.setdefault(split, {}).setdefault(name, []).append(m)
                for g, label in enumerate((*GROUPS, "all")):
                    subset = m if label == "all" else m[batch.group == g]
                    rows.append(dict(seed=seed, split=split, method=name, group=label,
                                     **metrics(subset)))
    with (folder / "by_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = {}
    for split, methods in data.items():
        report[split] = {
            "pooled": {k: metrics(np.vstack(v)) for k, v in methods.items()},
            "adaptive_minus": {k: bootstrap(methods["adaptive"], methods[k])
                               for k in ("fixed_mix", "adaptive_no_query", "tuned_rule")},
        }
    env = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
               node=subprocess.check_output(["node", "-v"], text=True).strip(), device="cpu")
    for name, obj in [("summary", report), ("runs", dict(env=env, rounds=log, splits=splits))]:
        (folder / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduction"))
    run(parser.parse_args().out)
