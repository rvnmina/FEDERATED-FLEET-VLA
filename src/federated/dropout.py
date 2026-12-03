"""Dropout stressor: robots that vanish mid-round.

``uniform``: every robot is silent with probability p, independently.

``biased``: dropout correlates with the data. Robots whose dominant zone is
on the *far* side of the table (read: the far end of the warehouse, worst
Wi-Fi) drop with probability p(1 + b), near-side robots with p(1 - b). The
mean rate is still about p, but the server now systematically hears less
about the far zones - so the global model under-learns them. This is the
case where dropout is not just "fewer clients" but a biased estimate of the
federated objective.
"""

from __future__ import annotations

from typing import List

import numpy as np

from src.fleet.heterogeneity import RobotSplit


def drop_probabilities(splits: List[RobotSplit], p: float, mode: str = "uniform",
                       bias: float = 0.8) -> np.ndarray:
    if not 0 <= p <= 1:
        raise ValueError(f"dropout p must be in [0, 1], got {p}")
    if mode == "uniform":
        return np.full(len(splits), p)
    if mode == "biased":
        far = np.array([s.dominant_zone.startswith("far") for s in splits])
        return np.clip(np.where(far, p * (1 + bias), p * (1 - bias)), 0.0, 1.0)
    raise ValueError(f"mode must be 'uniform' or 'biased', got {mode!r}")


def sample_participants(probs_drop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices of robots that report this round (may be empty)."""
    return np.flatnonzero(rng.random(len(probs_drop)) >= probs_drop)
