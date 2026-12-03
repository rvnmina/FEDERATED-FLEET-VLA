"""Everything that defines one federated (or baseline) run.

One YAML file = one ``FedConfig``. Unknown keys are rejected so a typo
(``dropout_P: 0.5``) fails loudly instead of silently running the default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import yaml

ALGORITHMS = ("fedavg", "fedprox", "centralised", "local")


@dataclass
class FedConfig:
    name: str = "run"
    algorithm: str = "fedavg"        # fedavg | fedprox | centralised | local
    seed: int = 0

    # fleet
    n_robots: int = 8
    alpha: float | None = 0.3        # Dirichlet concentration; null in YAML = IID
    episodes_per_robot: int = 25
    embodiment_mode: str = "same"    # same | mixed
    half_width: float = 0.15         # cube spawn square, metres

    # model
    chunk: int = 8
    hidden: int = 256
    depth: int = 2

    # optimisation
    rounds: int = 40
    local_epochs: float = 2.0
    batch_size: int = 64
    lr: float = 1e-3
    prox_mu: float = 0.0             # > 0 only for fedprox

    # IoT stressors (defaults = ideal network)
    topk_density: float = 1.0        # bandwidth: fraction of update entries sent
    error_feedback: bool = True
    value_bits: int = 32             # 32 | 16 | 8
    max_delay: int = 0               # staleness: tau ~ U{0..max_delay}
    staleness_beta: float = 0.0      # discount (1 + tau) ** -beta
    dropout_p: float = 0.0           # dropout: chance a robot is silent
    dropout_mode: str = "uniform"    # uniform | biased
    compute_fraction: float = 1.0    # energy: share of a full local round
    compute_spread: float = 0.0      # per-robot battery jitter

    # evaluation
    eval_episodes: int = 48
    eval_horizon: int = 100
    n_action_steps: int = 1
    eval_every: int = 0              # rounds between success evals; 0 = end only
    curve_episodes: int = 24
    local_eval_episodes: int = 16    # per robot, algorithm=local

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {self.algorithm!r}")
        if self.algorithm == "fedprox" and self.prox_mu <= 0:
            raise ValueError("fedprox needs prox_mu > 0")

    @classmethod
    def from_dict(cls, data: dict) -> "FedConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FedConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def with_(self, **changes) -> "FedConfig":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)
