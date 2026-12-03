"""Error bars. A success rate without an interval is an anecdote.

* ``wilson_interval`` - 95% interval for one success rate measured from
  ``n`` Bernoulli episodes. Better than mean +- 1.96 sqrt(p(1-p)/n), which
  gives nonsense (below 0, above 1) near p = 0 or 1 - exactly where many of
  our rates live.
* ``bootstrap_ci`` - 95% interval for a mean over seeds. Resample the seeds
  with replacement many times and take the 2.5% / 97.5% quantiles of the
  resampled means. No normality assumption.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    # At 0/n and n/n one end is exactly 0 or 1; floating point lands a hair inside.
    if successes == 0:
        lo = 0.0
    if successes == n:
        hi = 1.0
    return (lo, hi)


def bootstrap_ci(values: Sequence[float], n_boot: int = 5000, level: float = 0.95,
                 seed: int = 0) -> Tuple[float, float]:
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    if len(v) == 1:
        return (float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return (float(lo), float(hi))


def summarise(values: Sequence[float]) -> dict:
    v = [x for x in values if x is not None and not np.isnan(x)]
    lo, hi = bootstrap_ci(v)
    return {"mean": float(np.mean(v)) if v else float("nan"),
            "std": float(np.std(v)) if v else float("nan"),
            "ci_low": lo, "ci_high": hi, "n_seeds": len(v)}
