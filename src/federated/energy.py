"""Energy stressor: a finite compute budget per round, and FLOP accounting.

**Training side.** A robot's primary job is to work, not to train, and its
battery is finite. Each round a client may run only ``fraction`` of the steps
a full local round would take, jittered per robot by +-``spread`` (batteries
are not all equally charged):

    steps_k = max(1, round(full_steps_k * fraction * U(1 - spread, 1 + spread)))

**Inference side.** With action chunking, the policy runs one forward pass per
``n_action_steps`` control steps. Inference energy is proportional to
forward passes x FLOPs per pass; see ``src/evaluate/rollout.py``.

FLOPs are counted analytically (2 x multiply-adds per linear layer), and a
training step costs about 3 forward passes (forward + backward ~ 2x forward).
Analytic counts are exact for an MLP and stable across machines, unlike
wall-clock time on a shared laptop.
"""

from __future__ import annotations

import numpy as np


def budget_steps(full_steps: int, fraction: float, spread: float,
                 rng: np.random.Generator) -> int:
    if not 0 < fraction <= 1:
        raise ValueError(f"compute fraction must be in (0, 1], got {fraction}")
    if not 0 <= spread < 1:
        raise ValueError(f"spread must be in [0, 1), got {spread}")
    if full_steps == 0:
        return 0
    jitter = rng.uniform(1 - spread, 1 + spread) if spread > 0 else 1.0
    return max(1, int(round(full_steps * fraction * jitter)))


def train_flops(flops_per_forward: int, samples: int) -> int:
    """Forward + backward over ``samples`` examples (backward ~ 2x forward)."""
    return 3 * flops_per_forward * samples


def inference_flops(flops_per_forward: int, forward_passes: int) -> int:
    return flops_per_forward * forward_passes
