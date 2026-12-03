"""FedConfig loading, shipped configs, sweep job list, error bars."""

from pathlib import Path

import pytest
import yaml

from scripts.run_experiments import build_jobs
from src.evaluate.stats import bootstrap_ci, summarise, wilson_interval
from src.federated.config import FedConfig


@pytest.mark.parametrize("path", sorted(Path("configs").glob("fleet_*.yaml")))
def test_shipped_fleet_configs_load(path):
    cfg = FedConfig.from_yaml(path)
    assert cfg.n_robots >= 1 and cfg.rounds >= 1


def test_null_alpha_means_iid(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("alpha: null\n")
    assert FedConfig.from_yaml(p).alpha is None


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="dropout_P"):
        FedConfig.from_dict({"dropout_P": 0.5})


def test_algorithm_validated():
    with pytest.raises(ValueError):
        FedConfig(algorithm="fedsgd")
    with pytest.raises(ValueError, match="prox_mu"):
        FedConfig(algorithm="fedprox", prox_mu=0.0)


def test_sweep_jobs_are_unique_and_valid():
    jobs = build_jobs("configs/sweeps.yaml")
    outs = [j["out"] for j in jobs]
    assert len(outs) == len(set(outs))
    for j in jobs:
        FedConfig.from_dict(j["cfg"])  # every job is a valid config
    spec = yaml.safe_load(Path("configs/sweeps.yaml").read_text())
    assert {j["exp"] for j in jobs} == set(spec["experiments"])


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(0, 48)
    assert lo == 0.0 and 0.05 < hi < 0.09
    lo, hi = wilson_interval(48, 48)
    assert hi == pytest.approx(1.0) and 0.91 < lo < 0.95
    lo, hi = wilson_interval(24, 48)
    assert lo < 0.5 < hi


def test_bootstrap_and_summary():
    lo, hi = bootstrap_ci([0.5, 0.6, 0.7])
    assert 0.5 <= lo <= 0.6 <= hi <= 0.7
    s = summarise([1.0, 1.0, 1.0])
    assert s["mean"] == 1.0 and s["ci_low"] == 1.0 and s["n_seeds"] == 3
