"""Local training on one robot.

A federated round on a client is: receive the global weights, run some SGD
steps on private data, return the weights. Two optional twists live here
because they change *what the client computes*:

* ``prox_mu`` > 0 turns FedAvg into **FedProx**: the local loss gets an extra
  (mu/2)||w - w_global||^2 term that tethers the client to the global model
  and limits client drift under non-IID data.
* ``max_steps`` caps the work done this round - the **energy budget**.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from src.fleet.demos import ClientData
from src.federated.fedavg import State
from src.policy.mlp_policy import ChunkedMLPPolicy, bc_loss


def full_round_steps(n_samples: int, local_epochs: float, batch_size: int) -> int:
    """Optimiser steps for ``local_epochs`` passes over the client's data."""
    if n_samples == 0:
        return 0
    return max(1, math.ceil(local_epochs * n_samples / batch_size))


def local_train(
    policy: ChunkedMLPPolicy,
    data: ClientData,
    steps: int,
    batch_size: int,
    lr: float,
    rng: np.random.Generator,
    prox_mu: float = 0.0,
    global_state: State | None = None,
) -> dict:
    """Train ``policy`` in place for ``steps`` minibatch steps.

    Minibatches walk through a fresh random permutation each epoch, so every
    sample is seen once per epoch. A fresh Adam is created every round: the
    optimiser state is client-local and is never sent to the server.
    """
    if steps <= 0 or data.n_samples == 0:
        return {"steps": 0, "loss": float("nan"), "samples": 0}
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    obs = torch.from_numpy(data.obs)
    tgt = torch.from_numpy(data.target)
    anchor = None
    if prox_mu > 0:
        if global_state is None:
            raise ValueError("FedProx needs the global weights it is tethered to")
        anchor = {n: global_state[n] for n, _ in policy.named_parameters()}

    policy.train()
    order, pos, losses, seen = rng.permutation(data.n_samples), 0, [], 0
    for _ in range(steps):
        if pos >= len(order):
            order, pos = rng.permutation(data.n_samples), 0
        idx = torch.from_numpy(order[pos:pos + batch_size])
        pos += batch_size
        loss = bc_loss(policy, obs[idx], tgt[idx])
        if anchor is not None:
            prox = sum(((p - anchor[n]) ** 2).sum() for n, p in policy.named_parameters())
            loss = loss + 0.5 * prox_mu * prox
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        seen += len(idx)
    policy.eval()
    return {"steps": steps, "loss": float(np.mean(losses)), "samples": seen}


@torch.no_grad()
def eval_loss(policy: ChunkedMLPPolicy, data: ClientData, batch: int = 4096) -> float:
    """Behaviour-cloning MSE on held-out demos - a cheap per-round signal."""
    if data.n_samples == 0:
        return float("nan")
    policy.eval()
    tot = 0.0
    for i in range(0, data.n_samples, batch):
        o = torch.from_numpy(data.obs[i:i + batch])
        t = torch.from_numpy(data.target[i:i + batch])
        tot += float(((policy(o) - t) ** 2).mean()) * len(o)
    return tot / data.n_samples
