"""A small behaviour-cloning policy that predicts *chunks* of actions.

It mirrors the two SmolVLA ideas that matter for the experiments:

* **Action chunking.** One forward pass predicts the next ``chunk`` actions.
  At run time only the first ``n_action_steps`` are executed before the policy
  is queried again - SmolVLA's ``n_action_steps`` knob. Fewer forward passes
  per episode means less inference compute, at the cost of reacting later.
* **Bounded outputs.** ``tanh`` keeps every action inside robosuite's
  [-1, 1] action box, so no clipping is needed downstream.

85,304 parameters with the defaults (341 kB in fp32): small enough that
hundreds of federated runs fit on a CPU, large enough to solve Lift from
~200 demos.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from src.policy.lowdim import OBS_DIM, lowdim_features

ACTION_DIM = 7


class ChunkedMLPPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        chunk: int = 8,
        hidden: int = 256,
        depth: int = 2,
    ):
        super().__init__()
        self.obs_dim, self.action_dim, self.chunk = obs_dim, action_dim, chunk
        layers, d = [], obs_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, chunk * action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, obs_dim) -> (B, chunk, action_dim), every entry in [-1, 1]."""
        out = self.net(obs).view(-1, self.chunk, self.action_dim)
        return torch.tanh(out)

    def flops_per_forward(self) -> int:
        """Multiply-adds x 2 over the linear layers (activations are negligible)."""
        return sum(2 * m.in_features * m.out_features for m in self.net if isinstance(m, nn.Linear))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def bc_loss(policy: ChunkedMLPPolicy, obs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean-squared error between predicted and demonstrated action chunks."""
    return ((policy(obs) - target) ** 2).mean()


class ChunkRunner:
    """Turns a policy into a step-by-step controller with an action queue.

    The queue is the same mechanism as SmolVLA's ``deque(maxlen=n_action_steps)``:
    when it is empty, run one forward pass and refill it with the first
    ``n_action_steps`` actions of the predicted chunk.
    """

    def __init__(self, policy: ChunkedMLPPolicy, n_action_steps: int = 1):
        if not 1 <= n_action_steps <= policy.chunk:
            raise ValueError(f"n_action_steps must be in [1, {policy.chunk}], got {n_action_steps}")
        self.policy = policy
        self.n_action_steps = n_action_steps
        self.queue: deque = deque()
        self.forward_passes = 0

    def reset(self) -> None:
        # A stale queue would replay actions planned for the previous scene.
        self.queue.clear()

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        if not self.queue:
            x = torch.from_numpy(lowdim_features(obs)).unsqueeze(0)
            chunk = self.policy(x)[0].numpy()
            self.queue.extend(chunk[: self.n_action_steps])
            self.forward_passes += 1
        return self.queue.popleft()
