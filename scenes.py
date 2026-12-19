"""A controlled simulation at the output of the detector, in normalized units.

One episode asks which of two same-class boxes belongs to a target. The
environment can return one noisy mark reading if queried. No images or labels
from people are used. Test labels never enter the policy's state vector.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import numpy as np

LEFT, RIGHT, STOP, ASK = range(4)
GROUPS = ("separated", "crossing", "hidden")
BASE = (0.45, 0.35, 0.20)
PRICE = 0.18
TRACKER = Path(__file__).with_name("tracker.mjs")


@dataclass(frozen=True)
class EpisodeBatch:
    # Only x is available before the decision. cue is revealed after ASK.
    x: np.ndarray
    cue: np.ndarray
    truth: np.ndarray
    group: np.ndarray
    raw: np.ndarray

    def __len__(self):
        return len(self.truth)


def generate(seed, n, mix=BASE, shift=False):
    """Draw independent episodes, each with an identified starting cup.

    Separated cups move little. Crossing cups approach one another, but may
    turn. In hidden pairs the final assignment is a fair coin independent of
    the observed boxes. The simulator still knows the physical identity.
    """
    rng = np.random.default_rng(seed)
    group = rng.choice(3, n, p=mix)
    mid = rng.uniform(0.39, 0.61, n)
    sign = rng.choice([-1, 1], n)
    sep = np.choose(group, [rng.uniform(.20, .31, n), rng.uniform(.075, .19, n),
                            rng.uniform(.095, .22, n)])
    elapsed = np.choose(group, [rng.integers(250, 430, n), rng.integers(300, 670, n),
                                rng.integers(460, 951, n)])
    # An extrapolation from two past positions, already scaled by elapsed time.
    step = np.choose(group, [rng.uniform(-.08, .25, n), rng.uniform(.25, 1.20, n),
                             rng.uniform(.25, 1.15, n)]) * sep
    a, b = mid + sign * sep / 2, mid - sign * sep / 2
    predicted = a - sign * step
    drift = rng.normal(0, .045 if shift else .016, n)
    noise = .024 if shift else .010
    delta = (predicted - mid) + rng.normal(0, noise, n)
    # A turn reverses a projected side. Hidden episodes deliberately break
    # the link between pre-gap motion and the label.
    turn = (group == 1) & (rng.random(n) < (.24 if shift else .10))
    delta[turn] *= -1
    truth = (delta > 0).astype(int)
    hidden = group == 2
    truth[hidden] = rng.integers(2, size=hidden.sum())
    span = np.clip(np.abs(delta), .025, .20)
    left = mid + drift - span
    right = mid + drift + span
    # Position noise is measured before the target is assigned to a side.
    left += np.clip(rng.normal(0, noise, n), -.020, .020)
    right += np.clip(rng.normal(0, noise, n), -.020, .020)
    reverse = rng.integers(2, size=n)
    raw = np.column_stack((a, b, left, right, elapsed, reverse))
    # Quality is a visible proxy for how easy it is to read a distinguishing
    # mark from a second view. It does not reveal the mark or the answer.
    quality = rng.uniform(0, 1, n)
    readable = rng.random(n) < (.25 + .72 * quality)
    bad = rng.random(n) < ((.27 if shift else .12) * (1 - quality) + .015)
    cue = np.where(readable, np.where(bad, 1 - truth, truth), -1)
    mid_after = (left + right) / 2
    x = np.column_stack(((a - mid_after) / .15, (b - mid_after) / .15,
                         (predicted - mid_after) / .15, (right - left) / .25,
                         (elapsed - 500) / 300, (quality - .5) * 2))
    return EpisodeBatch(x.astype(np.float32), cue, truth, group, raw)


def swan(batch):
    """Replay the original greedy matching rule using Node, with no labels."""
    data = json.dumps(batch.raw.tolist(), separators=(",", ":"))
    out = subprocess.run(["node", str(TRACKER)], input=data, capture_output=True,
                         text=True, check=True)
    return np.asarray(json.loads(out.stdout), dtype=int)


def motion(batch):
    return (batch.x[:, 2] > 0).astype(int)


def terminal(actions, truth):
    # A correct answer earns 1. One wrong answer cancels four correct ones.
    return np.where(actions == STOP, 0., np.where(actions == truth, 1., -4.))


def outcomes(batch, first, final, price=PRICE):
    """Use second-stage decisions only in episodes that paid for a view."""
    if np.any((first < LEFT) | (first > ASK)) or np.any((final < LEFT) | (final > STOP)):
        raise ValueError("illegal action")
    ask = first == ASK
    answer = np.where(ask, final, first)
    wrong = (answer != STOP) & (answer != batch.truth)
    return np.column_stack((terminal(answer, batch.truth) - ask * price,
                            answer != STOP, wrong, ask))


def heuristic(batch, margin, quality_floor):
    """A non-learning control with access to the same optional observation."""
    unsure = np.abs(batch.x[:, 2]) < margin
    ask = unsure & (batch.x[:, 5] >= quality_floor)
    first = np.where(ask, ASK, np.where(unsure, STOP, motion(batch)))
    after = np.where(batch.cue < 0, STOP, batch.cue)
    return outcomes(batch, first, after)
