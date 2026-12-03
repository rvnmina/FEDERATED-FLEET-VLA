"""Run every sweep in ``configs/sweeps.yaml`` in parallel, resumably.

    python -m scripts.run_experiments
    python -m scripts.run_experiments --only noniid bandwidth --workers 4
    python -m scripts.run_experiments --list         # print the job list and exit

One process per CPU core; each job is one (experiment, setting, algorithm,
seed). A job whose result file exists is skipped, so re-running after an
interruption finishes the rest. Then: ``python -m scripts.make_figures``.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import yaml

RUN_DIR = Path("results/runs")


def _fmt(v) -> str:
    return "iid" if v is None else str(v)


def build_jobs(sweeps_path: str, only=None):
    spec = yaml.safe_load(Path(sweeps_path).read_text())
    base = yaml.safe_load(Path(spec["base"]).read_text())
    jobs = []
    for exp, e in spec["experiments"].items():
        if only and exp not in only:
            continue
        fixed = e.get("fixed", {})
        (key, values), = (e.get("vary") or {"_": [None]}).items()
        for value, alg, seed in itertools.product(values, e.get("algorithms", ["fedavg"]), spec["seeds"]):
            cfg = {**base, **fixed, "algorithm": alg, "seed": seed, "name": exp}
            if key != "_":
                cfg[key] = value
            if alg != "fedprox":
                cfg["prox_mu"] = 0.0
            tag = f"{key}={_fmt(value)}"
            out = RUN_DIR / exp / f"{tag}__{alg}__seed{seed}.json"
            jobs.append({"exp": exp, "tag": tag, "key": key, "value": value, "cfg": cfg, "out": str(out)})
    return jobs


def _run(job):
    import src.utils.headless  # noqa: F401
    import torch
    torch.set_num_threads(1)
    from src.federated.config import FedConfig
    from src.federated.io import pools_for, save_result
    from src.federated.runner import run
    from src.utils.seed import seed_everything

    t0 = time.time()
    try:
        cfg = FedConfig.from_dict(job["cfg"])
        seed_everything(cfg.seed)
        pools, val_pools = pools_for(cfg)
        res = run(cfg, pools, val_pools)
        res["experiment"] = {"name": job["exp"], "tag": job["tag"], "key": job["key"], "value": job["value"]}
        save_result(res, job["out"])
        return job["out"], res["eval"]["success_rate"], round(time.time() - t0, 1), None
    except Exception:
        return job["out"], None, round(time.time() - t0, 1), traceback.format_exc()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweeps", default="configs/sweeps.yaml")
    p.add_argument("--only", nargs="*")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    jobs = build_jobs(args.sweeps, args.only)
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if args.list:
        for j in todo:
            print(" ", j["out"])
        return
    # Slowest first (local-only evaluates every robot separately).
    todo.sort(key=lambda j: (j["cfg"]["algorithm"] != "local", j["cfg"].get("eval_every", 0) == 0))

    t0, failed = time.time(), 0
    with Pool(args.workers) as pool:
        for i, (out, sr, wall, err) in enumerate(pool.imap_unordered(_run, todo), 1):
            if err:
                failed += 1
                print(f"[{i}/{len(todo)}] FAILED {out}\n{err}", flush=True)
            else:
                print(f"[{i}/{len(todo)}] {out}  success={sr:.2f}  {wall}s", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min, {failed} failed")


if __name__ == "__main__":
    main()
