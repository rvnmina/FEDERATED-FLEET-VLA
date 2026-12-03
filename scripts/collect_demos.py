"""Collect expert demonstration pools for every (embodiment, zone) pair.

    python -m scripts.collect_demos                      # everything (~5 min on 4 cores)
    python -m scripts.collect_demos --embodiments Panda+default --per-zone 40

Writes ``data/demos/<split>/<embodiment>__<zone>.npz``. ``train`` pools are
partitioned among robots; ``val`` pools are a held-out set used only to
compute validation loss, never for training.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

from src.fleet.heterogeneity import EMBODIMENTS, ZONES, embodiment_name

DEMO_DIR = Path("data/demos")
TRAIN_SEED, VAL_SEED = 101, 202


def _job(args):
    split, robot, gripper, zone, n, seed, half_width = args
    import src.utils.headless  # noqa: F401
    import torch
    torch.set_num_threads(1)
    from src.fleet.demos import collect_pool, save_pool

    t0 = time.time()
    eps = collect_pool(robot, gripper, zone, n, seed=seed, half_width=half_width)
    out = DEMO_DIR / split / f"{embodiment_name(robot, gripper)}__{zone}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_pool(out, eps)
    return split, embodiment_name(robot, gripper), zone, len(eps), round(time.time() - t0, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embodiments", nargs="*", help="subset, e.g. Panda+default IIWA+PandaGripper")
    p.add_argument("--per-zone", type=int, default=150, help="train demos per zone, main embodiment")
    p.add_argument("--per-zone-other", type=int, default=50, help="train demos per zone, other embodiments")
    p.add_argument("--val-per-zone", type=int, default=15)
    p.add_argument("--half-width", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()

    embs = [e for e in EMBODIMENTS if not args.embodiments or embodiment_name(*e) in args.embodiments]
    jobs = []
    for i, (robot, gripper) in enumerate(embs):
        main_emb = (robot, gripper) == EMBODIMENTS[0]
        n_train = args.per_zone if main_emb else args.per_zone_other
        n_val = args.val_per_zone if main_emb else max(5, args.val_per_zone // 2)
        for zone in ZONES:
            jobs.append(("train", robot, gripper, zone, n_train, TRAIN_SEED, args.half_width))
            jobs.append(("val", robot, gripper, zone, n_val, VAL_SEED, args.half_width))
    # Longest jobs first so the pool finishes evenly.
    jobs.sort(key=lambda j: -j[4])

    t0 = time.time()
    summary = []
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(_job, jobs):
            summary.append(res)
            print("  %-5s %-28s %-11s %4d eps  %6.1fs" % res, flush=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    (DEMO_DIR / "summary.json").write_text(json.dumps(
        {"jobs": summary, "wall_s": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {DEMO_DIR}")


if __name__ == "__main__":
    main()
