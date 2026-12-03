"""FedAvg from scratch - no framework.

Hand-rolled on purpose: every IoT stressor in this project is an
intervention *inside* the aggregation loop (what gets sent, when it arrives,
who shows up, how much work was done), and a framework would hide exactly
those seams.

The model is treated as a dict ``name -> tensor`` restricted to the keys that
are actually trained. For the small policy that is every parameter; for
SmolVLA it is only the action expert, which is why ``trainable_keys`` exists.

Reference
---------
McMahan, Moore, Ramage, Hampson, y Arcas (2017). Communication-Efficient
Learning of Deep Networks from Decentralized Data. AISTATS. arXiv:1602.05629
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import torch

State = Dict[str, torch.Tensor]
Spec = List[Tuple[str, torch.Size]]


def clone_state(state: State) -> State:
    return {k: v.detach().clone() for k, v in state.items()}


def get_state(model: torch.nn.Module, keys: Iterable[str] | None = None) -> State:
    """Copy of the model's floating-point parameters (optionally a subset)."""
    sd = model.state_dict()
    keys = list(keys) if keys is not None else [k for k, v in sd.items() if v.is_floating_point()]
    return {k: sd[k].detach().clone() for k in keys}


def set_state(model: torch.nn.Module, state: State) -> None:
    model.load_state_dict(state, strict=False)


def flatten(state: State) -> Tuple[torch.Tensor, Spec]:
    """Dict of tensors -> one flat vector + the spec to undo it.

    Compression (top-k) is defined over the whole update, not per tensor,
    so the update is flattened before it is sparsified.
    """
    spec = [(k, v.shape) for k, v in state.items()]
    return torch.cat([v.reshape(-1).float() for v in state.values()]), spec


def unflatten(vec: torch.Tensor, spec: Spec) -> State:
    out, i = {}, 0
    for k, shape in spec:
        n = int(torch.Size(shape).numel())
        out[k] = vec[i:i + n].view(shape).clone()
        i += n
    return out


def delta(new: State, old: State) -> State:
    """Client update: what local training changed."""
    return {k: new[k] - old[k] for k in new}


def weighted_average(deltas: Sequence[State], weights: Sequence[float],
                     normaliser: float | None = None) -> State:
    """sum_k w_k * delta_k / normaliser   (normaliser defaults to sum_k w_k).

    With ``weights = n_k`` (samples per client) this is exactly the FedAvg
    aggregate, i.e. the update that minimises sum_k (n_k / n) F_k(w).

    Passing ``normaliser = sum_k n_k`` while the weights are discounted
    (``n_k * s_k`` with s_k <= 1) makes discounted updates move the model
    *less*, instead of merely re-weighting them against each other.
    """
    if len(deltas) != len(weights) or not deltas:
        raise ValueError("need one weight per update and at least one update")
    total = float(sum(weights)) if normaliser is None else float(normaliser)
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    return {
        k: sum(float(w) * d[k] for d, w in zip(deltas, weights)) / total
        for k in deltas[0]
    }


def apply_delta(state: State, d: State, server_lr: float = 1.0) -> State:
    return {k: state[k] + server_lr * d[k] for k in state}


def fedavg_round(client_updates: Sequence[State], client_weights: Sequence[float]) -> State:
    """One FedAvg aggregation: the averaged delta to add to the global model."""
    return weighted_average(client_updates, client_weights)
