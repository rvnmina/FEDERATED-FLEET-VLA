"""Train one fleet with FedAvg (or a baseline) and report the result.

    python -m scripts.run_fedavg --config configs/fleet_8.yaml
    python -m scripts.run_fedavg --config configs/fleet_8.yaml --algorithm fedprox --set prox_mu=0.01
    python -m scripts.run_fedavg --config configs/fleet_8.yaml --set alpha=0.05 rounds=20

``--set key=value`` overrides any FedConfig field (values parsed as YAML,
so ``alpha=null`` means IID). Needs demo pools: ``python -m scripts.collect_demos``.
"""

from __future__ import annotations

import argparse

import yaml

import src.utils.headless  # noqa: F401  (must precede robosuite)
from src.federated.config import FedConfig  # noqa: E402
from src.federated.io import headline, pools_for, save_result  # noqa: E402
from src.federated.runner import run  # noqa: E402
from src.fleet.heterogeneity import describe_fleet, make_split, assign_embodiments  # noqa: E402
from src.utils.instrument import run_info  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402


def parse_overrides(items):
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--algorithm", choices=["fedavg", "fedprox", "centralised", "local"])
    p.add_argument("--seed", type=int)
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config fields")
    p.add_argument("--out", help="result JSON path (default results/<name>/<algorithm>_seed<k>.json)")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    cfg = FedConfig.from_yaml(args.config)
    changes = parse_overrides(args.set)
    if args.algorithm:
        changes["algorithm"] = args.algorithm
    if args.seed is not None:
        changes["seed"] = args.seed
    cfg = FedConfig.from_dict({**cfg.to_dict(), **changes})

    seed_everything(cfg.seed)
    splits = assign_embodiments(make_split(cfg.n_robots, cfg.alpha, cfg.episodes_per_robot, cfg.seed),
                                cfg.embodiment_mode)
    print(describe_fleet(splits))
    pools, val_pools = pools_for(cfg)
    result = run(cfg, pools, val_pools, verbose=args.verbose)
    result["run_info"] = run_info(cfg.seed)
    out = args.out or f"results/{cfg.name}/{cfg.algorithm}_seed{cfg.seed}.json"
    save_result(result, out)
    print(headline(result))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
