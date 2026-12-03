"""Shared helpers for the command-line scripts: load demo pools, save results."""

from __future__ import annotations

import json
from pathlib import Path

from src.fleet.demos import load_pools
from src.fleet.heterogeneity import EMBODIMENTS, embodiment_name

DEMO_DIR = Path("data/demos")


def pools_for(cfg):
    """Train/val pools for exactly the embodiments this config's fleet uses."""
    if cfg.embodiment_mode == "same":
        embs = [embodiment_name(*EMBODIMENTS[0])]
    else:
        embs = [embodiment_name(*e) for e in EMBODIMENTS[: cfg.n_robots]]
    return load_pools(DEMO_DIR, "train", embs), load_pools(DEMO_DIR, "val", embs)


def save_result(result: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=float) + "\n")
    return path


def headline(result: dict) -> str:
    ev = result["eval"]
    cfg = result["config"]
    up = result.get("uplink_bytes_per_update")
    up_s = f"  uplink/update={up / 1e3:.1f} kB" if up else ""
    return (f"[{cfg['algorithm']}] success={ev['success_rate']:.2f} "
            f"({ev['successes']}/{ev['n_episodes']})  val_loss={result['final_val_loss']:.4f}"
            f"{up_s}  ({result['wall_s']}s)")
