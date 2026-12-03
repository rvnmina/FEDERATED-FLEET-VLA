"""Federated fine-tuning of the real SmolVLA on a tiny fleet - run on your Mac.

    python -m scripts.run_smolvla_fleet                     # 2 robots, 2 rounds, CPU
    python -m scripts.run_smolvla_fleet --device mps        # Apple GPU, much faster
    python -m scripts.run_smolvla_fleet --robots 3 --rounds 3 --local-steps 5

What it measures (the numbers the MLP sweeps cannot give you):
  * trainable_fraction and per-update payload of the real 450M model
  * payload after top-k at several densities (same compressor as the sweeps)
  * seconds per local training step, peak memory
  * that FedAvg + error-feedback top-k run end-to-end on SmolVLA

Needs the Hugging Face download (~1 GB, cached after the first run) and
robosuite with offscreen rendering. Results: results/smolvla_fleet/result.json
This script cannot run in the cloud container (huggingface.co is blocked
there); it was written against the LeRobot 0.6.1 source.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import src.utils.headless  # noqa: F401
from src.federated.compress import Compressor, payload_bytes
from src.federated.fedavg import apply_delta, delta, flatten, get_state, set_state, unflatten
from src.fleet.heterogeneity import ZONES, zone_region
from src.policy.obs_adapter import TASK_PROMPTS
from src.policy.smolvla_client import SmolVLAClient, collect_visual_episodes
from src.policy.smolvla_wrapper import PolicyConfig, SmolVLAWrapper
from src.utils.instrument import process_memory_bytes, run_info
from src.utils.seed import seed_everything


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robots", type=int, default=2)
    p.add_argument("--episodes", type=int, default=3, help="demos per robot")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--local-steps", type=int, default=3)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--density", type=float, default=0.01, help="top-k density used for training")
    p.add_argument("--device", default="cpu")
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/smolvla_fleet/result.json")
    args = p.parse_args()

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    cameras = ("agentview", "robot0_eye_in_hand")
    prompt = TASK_PROMPTS["lift"]
    t_start = time.time()

    print("loading SmolVLA ...", flush=True)
    wrapper = SmolVLAWrapper(PolicyConfig(device=args.device)).load()
    wrapper.configure_for_env(cameras, args.image_size, action_dim=7, n_action_steps=10)
    size = wrapper.size_report()
    keys = sorted(wrapper.trainable_keys())
    n_train = sum(p.numel() for p in wrapper.policy.parameters() if p.requires_grad)
    print(json.dumps(size, indent=2), flush=True)

    # Analytic payload at every density, same formula as the MLP sweeps.
    payloads = {f"{d:g}": {f"{b}bit": payload_bytes(n_train, max(1, int(round(d * n_train))), b) / 1e6
                           for b in (32, 16, 8)}
                for d in (1.0, 0.1, 0.01, 0.001)}

    print("collecting camera demos ...", flush=True)
    clients = []
    for k in range(args.robots):
        zone = ZONES[k % len(ZONES)]  # one zone per robot: maximally non-IID
        eps = collect_visual_episodes("Panda", args.episodes, cameras, args.image_size,
                                      seed=1000 + k, region=zone_region(zone, 0.15))
        clients.append(SmolVLAClient(wrapper, eps, cameras, prompt))
        print(f"  robot {k}: zone={zone} demos={len(eps)} samples={clients[-1].n_samples}", flush=True)

    model = wrapper.policy
    global_state = get_state(model, keys)
    comp = Compressor(args.density, error_feedback=True, value_bits=32)
    rounds = []
    for r in range(args.rounds):
        total_n = sum(c.n_samples for c in clients)
        agg = None
        info_round = []
        for k, c in enumerate(clients):
            set_state(model, global_state)
            info = c.local_train(args.local_steps, args.batch, args.lr, rng)
            vec, spec = flatten(delta(get_state(model, keys), global_state))
            sent, nbytes = comp.compress(k, vec)
            w = c.n_samples / total_n
            agg = sent * w if agg is None else agg + sent * w
            info_round.append({**info, "uplink_mb": nbytes / 1e6, "rss_gb": process_memory_bytes() / 1e9})
            del vec, sent
        global_state = apply_delta(global_state, unflatten(agg, spec))
        rounds.append({"round": r + 1, "clients": info_round})
        print(f"round {r + 1}: " + "  ".join(
            f"loss={i['loss']:.4f} step={i['median_step_s']:.1f}s up={i['uplink_mb']:.2f}MB" for i in info_round),
            flush=True)
    set_state(model, global_state)

    result = {
        "size_report": size,
        "payload_mb_by_density": payloads,
        "train_density": args.density,
        "rounds": rounds,
        "median_step_s": float(np.median([c["median_step_s"] for r in rounds for c in r["clients"]])),
        "peak_rss_gb": max(c["rss_gb"] for r in rounds for c in r["clients"]),
        "args": vars(args),
        "wall_s": round(time.time() - t_start, 1),
        "run_info": run_info(args.seed),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"\ntrainable fraction: {size['trainable_fraction']:.3f}  "
          f"dense update: {size['trainable_payload_mb']:.1f} MB  "
          f"at density {args.density}: {payloads[f'{args.density:g}']['32bit'] if f'{args.density:g}' in payloads else 'n/a'} MB")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
