"""A two-decision value policy for an active perception problem.

Full-information simulation lets us score left, right and stop on every row.
The value of a query depends on the next policy. Train that policy out of
fold before assigning a realized return to ASK on the held-out half.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from scenes import ASK, STOP, PRICE, terminal, outcomes


def net(width, outputs):
    return nn.Sequential(nn.Linear(width, 32), nn.SiLU(),
                         nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, outputs))


def fit(x, y, seed, epochs=105):
    torch.manual_seed(seed)
    model = net(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.018, weight_decay=.001)
    # Full batch keeps runs deterministic. Rewards are bounded in [-4.18, 1].
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = (model(x) - y).square().mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("non-finite value loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, x):
    return model(torch.as_tensor(x, dtype=torch.float32)).numpy()


def second_state(x, cue):
    # Readable mark at left / at right / unavailable. No true ID as input.
    return np.column_stack((x, cue == 0, cue == 1)).astype(np.float32)


def choose(values):
    # STOP has a known value of zero instead of an estimated one.
    return np.column_stack((values, np.zeros(len(values)))).argmax(axis=1)


@dataclass
class Policy:
    first: nn.Module
    second: nn.Module

    def decide(self, x, allow_query=True):
        q = predict(self.first, x)
        first = choose(q[:, :2])
        if allow_query:
            best = np.maximum(q[:, :2].max(axis=1), 0.)
            first[q[:, 2] > best] = ASK
        return first

    def act(self, batch, allow_query=True):
        first = self.decide(batch.x, allow_query)
        final = np.full(len(batch), STOP, dtype=int)
        mask = first == ASK
        if mask.any():
            observed = second_state(batch.x[mask], batch.cue[mask])
            final[mask] = choose(predict(self.second, observed))
        return outcomes(batch, first, final)

    def save(self, path):
        torch.save({"first": self.first.state_dict(), "second": self.second.state_dict()}, path)

    @classmethod
    def load(cls, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        p = cls(net(6, 3), net(8, 2))
        for name in ("first", "second"):
            model = getattr(p, name)
            model.load_state_dict(weights[name])
            model.eval()
        return p


def train(batch, seed):
    second_x = second_state(batch.x, batch.cue)
    returns = np.column_stack([terminal(np.full(len(batch), a), batch.truth)
                               for a in (0, 1)])
    # Each simulator row has a potential second observation. The initial
    # state omits it. A policy cannot know which specific queries will work.
    next_actions = np.full(len(batch), -1)
    fold = np.arange(len(batch)) % 2
    for f in (0, 1):
        valid = fold == f
        model = fit(second_x[~valid], returns[~valid], seed + f)
        next_actions[valid] = choose(predict(model, second_x[valid]))
    if np.any(next_actions < 0):
        raise RuntimeError("incomplete cross-fitting")
    ask_return = terminal(next_actions, batch.truth) - PRICE
    first = fit(batch.x, np.column_stack((returns, ask_return)), seed + 2)
    second = fit(second_x, returns, seed + 3)
    return Policy(first, second)
