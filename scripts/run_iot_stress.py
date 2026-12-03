"""FedAvg with one IoT stressor switched on, swept over several levels.

    python -m scripts.run_iot_stress --config configs/fleet_8.yaml --stressor bandwidth
    python -m scripts.run_iot_stress --config configs/fleet_8.yaml --stressor stale --levels 0 2 8
    python -m scripts.run_iot_stress --config configs/fleet_8.yaml --stressor dropout --seeds 0 1 2

Stressors and the config field each one sweeps:
  bandwidth  topk_density      fraction of update entries sent (error feedback on)
  stale      max_delay         staleness tau ~ U{0..max_delay} rounds
  dropout    dropout_p         chance a robot is silent in a round
  energy     compute_fraction  share of a full local round a robot can afford
  chunking   n_action_steps    actions executed per forward pass (inference energy)

For the complete, resumable set of sweeps used in the paper, use
``python -m scripts.run_experiments`` instead.
"""

from __future__ import annotations

import argparse
import json

import src.utils.headless  # noqa: F401
from src.evaluate.stats import summarise
from src.federated.config import FedConfig
from src.federated.io import headline, pools_for, save_result
from src.federated.runner import run
from src.utils.seed import seed_everything

STRESSORS = {
    "bandwidth": ("topk_density", [1.0, 0.1, 0.01, 0.001]),
    "stale": ("max_delay", [0, 1, 2, 4, 8]),
    "dropout": ("dropout_p", [0.0, 0.25, 0.5, 0.75, 0.9]),
    "energy": ("compute_fraction", [1.0, 0.5, 0.25, 0.1, 0.05]),
    "chunking": ("n_action_steps", [1, 2, 4, 8]),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--stressor", choices=sorted(STRESSORS), required=True)
    p.add_argument("--levels", nargs="*", type=float, help="override the default levels")
    p.add_argument("--seeds", nargs="*", type=int, default=[0])
    args = p.parse_args()

    key, levels = STRESSORS[args.stressor]
    if args.levels:
        levels = args.levels
    if key in ("max_delay", "n_action_steps"):
        levels = [int(v) for v in levels]
    base = FedConfig.from_yaml(args.config)
    pools = val_pools = None
    table = []
    for level in levels:
        rates = []
        for seed in args.seeds:
            cfg = base.with_(**{key: level, "seed": seed, "algorithm": "fedavg",
                                "name": f"stress_{args.stressor}"})
            if pools is None:
                pools, val_pools = pools_for(cfg)
            seed_everything(seed)
            res = run(cfg, pools, val_pools)
            save_result(res, f"results/stress_{args.stressor}/{key}={level}_seed{seed}.json")
            print(f"{key}={level} seed={seed}  {headline(res)}", flush=True)
            rates.append(res["eval"]["success_rate"])
        table.append({key: level, **summarise(rates)})
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
