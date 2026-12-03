"""Staleness stressor: updates computed on an out-of-date global model.

On a real fleet the server cannot wait for the slowest robot. A robot that
was offline, charging or in another time zone trains on the model it last
downloaded - ``tau`` rounds old - and its update lands on a model that has
moved on since.

Each round every participating client draws ``tau`` uniformly from
{0, ..., max_delay}, trains from the global model of round ``t - tau`` and
its update is applied at round ``t``. The server may discount old updates:

    w_{t+1} = w_t + sum_k  s(tau_k) * n_k * delta_k / sum_k n_k
    s(tau)  = (1 + tau) ** (-beta)

beta = 0 is naive asynchronous FedAvg; beta = 0.5 is the common
polynomial staleness discount (FedAsync, Xie et al. 2019). The denominator
is sum_k n_k, not sum_k s(tau_k) n_k: otherwise, when every client is equally
stale, the discount cancels out and does nothing.

Why staleness hurts so much with delta aggregation: a client that starts
from w_{t-tau} and trains to near the optimum returns
delta ~ w* - w_{t-tau}. That delta *includes* the progress the server already
made between t - tau and t, so adding it to w_t applies that progress twice
- an overshoot that grows with tau.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from src.federated.fedavg import State, clone_state


def staleness_weight(tau: int, beta: float) -> float:
    if tau < 0:
        raise ValueError("staleness cannot be negative")
    return float((1.0 + tau) ** (-beta))


class ModelHistory:
    """The last ``max_delay + 1`` global models, newest last."""

    def __init__(self, max_delay: int):
        if max_delay < 0:
            raise ValueError("max_delay must be >= 0")
        self.max_delay = max_delay
        self._h: deque = deque(maxlen=max_delay + 1)

    def push(self, state: State) -> None:
        self._h.append(clone_state(state))

    def get(self, tau: int) -> tuple[State, int]:
        """Model from ``tau`` rounds ago, clamped to the oldest one kept.

        Returns the effective staleness: early in training there is no model
        from 8 rounds ago, so the true delay is shorter.
        """
        tau_eff = min(tau, len(self._h) - 1)
        return self._h[-1 - tau_eff], tau_eff


def sample_delays(n: int, max_delay: int, rng: np.random.Generator) -> np.ndarray:
    if max_delay == 0:
        return np.zeros(n, dtype=int)
    return rng.integers(0, max_delay + 1, size=n)
