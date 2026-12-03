"""One complete experiment: build the fleet, train, evaluate, report.

``run(cfg, pools, val_pools)`` handles four algorithms:

* ``centralised`` - pool every robot's data and train one model. The
  *ceiling*: what you could get if privacy and bandwidth did not matter.
* ``local``       - every robot trains alone on its own data. The *floor*:
  what you get with no collaboration at all.
* ``fedavg``      - federated averaging, with any combination of the four
  IoT stressors switched on.
* ``fedprox``     - FedAvg plus a proximal term against client drift.

Compute is matched: every algorithm performs the same total number of
optimiser steps, so differences come from *how* data is combined, not from
how much training was done.
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import torch

from src.evaluate.rollout import evaluate_policy
from src.federated import compress, dropout, energy, stale
from src.federated.client import eval_loss, full_round_steps, local_train
from src.federated.config import FedConfig
from src.federated.fedavg import (apply_delta, delta, flatten, get_state, set_state,
                                  unflatten, weighted_average)
from src.fleet.demos import ClientData, build_client_datasets, episodes_to_data
from src.fleet.heterogeneity import (assign_embodiments, heterogeneity_index, make_split)
from src.policy.mlp_policy import ChunkedMLPPolicy


def _concat(datas: List[ClientData]) -> ClientData:
    datas = [d for d in datas if d.n_samples]
    counts: Dict[str, int] = {}
    for d in datas:
        for z, c in d.zone_counts.items():
            counts[z] = counts.get(z, 0) + c
    return ClientData(np.concatenate([d.obs for d in datas]),
                      np.concatenate([d.target for d in datas]),
                      sum(d.n_episodes for d in datas), counts)


def _evaluate(model, cfg: FedConfig, embodiments, n_episodes: int, seed_offset: int = 0):
    return evaluate_policy(model, embodiments, n_episodes, seed=cfg.seed + seed_offset,
                           horizon=cfg.eval_horizon, n_action_steps=cfg.n_action_steps,
                           half_width=cfg.half_width)


def run(cfg: FedConfig, pools, val_pools, verbose: bool = False) -> Dict:
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng([cfg.seed, 99])

    # ---------------------------------------------------------------- fleet
    splits = assign_embodiments(
        make_split(cfg.n_robots, cfg.alpha, cfg.episodes_per_robot, cfg.seed), cfg.embodiment_mode)
    data, reused = build_client_datasets(splits, pools, cfg.chunk, cfg.seed)
    fleet_embs = [(s.robot, s.gripper) for s in splits]
    embodiments = list(dict.fromkeys(fleet_embs))
    val = episodes_to_data(
        [e for emb in embodiments for zone_eps in val_pools[f"{emb[0]}+{emb[1] or 'default'}"].values()
         for e in zone_eps], cfg.chunk)

    model = ChunkedMLPPolicy(chunk=cfg.chunk, hidden=cfg.hidden, depth=cfg.depth)
    init_state = get_state(model)
    n_params = model.n_params()
    fpf = model.flops_per_forward()
    dense_bytes = compress.payload_bytes(n_params, n_params, 32)
    full_steps = [full_round_steps(d.n_samples, cfg.local_epochs, cfg.batch_size) for d in data]

    history: List[Dict] = []
    curve: List[Dict] = []
    totals = {"uplink_bytes": 0, "downlink_bytes": 0, "train_flops": 0, "updates_sent": 0}
    result: Dict = {}

    # ---------------------------------------------------------------- centralised
    if cfg.algorithm == "centralised":
        pooled = _concat(data)
        steps_per_round = full_round_steps(pooled.n_samples, cfg.local_epochs, cfg.batch_size)
        for r in range(cfg.rounds):
            info = local_train(model, pooled, steps_per_round, cfg.batch_size, cfg.lr, rng)
            totals["train_flops"] += energy.train_flops(fpf, info["samples"])
            history.append({"round": r + 1, "val_loss": eval_loss(model, val), "train_loss": info["loss"]})
            if cfg.eval_every and (r + 1) % cfg.eval_every == 0:
                ev = _evaluate(model, cfg, embodiments, cfg.curve_episodes, seed_offset=100)
                curve.append({"round": r + 1, "success_rate": ev["success_rate"]})
        result["eval"] = _evaluate(model, cfg, embodiments, cfg.eval_episodes)

    # ---------------------------------------------------------------- local only
    elif cfg.algorithm == "local":
        per_robot = []
        for k, d in enumerate(data):
            set_state(model, init_state)
            info = local_train(model, d, cfg.rounds * full_steps[k], cfg.batch_size, cfg.lr, rng)
            totals["train_flops"] += energy.train_flops(fpf, info["samples"])
            # Each robot is judged on the whole table, for its own body.
            ev = _evaluate(model, cfg, [fleet_embs[k]], cfg.local_eval_episodes, seed_offset=k)
            per_robot.append({"robot": k, "val_loss": eval_loss(model, val), **ev})
        n = sum(p["n_episodes"] for p in per_robot)
        result["eval"] = {
            "success_rate": float(np.mean([p["success_rate"] for p in per_robot])),
            "successes": int(sum(p["successes"] for p in per_robot)),
            "n_episodes": n,
            "per_robot": per_robot,
        }
        history.append({"round": cfg.rounds, "val_loss": float(np.mean([p["val_loss"] for p in per_robot]))})

    # ---------------------------------------------------------------- federated
    else:
        global_state = get_state(model)
        comp = compress.Compressor(cfg.topk_density, cfg.error_feedback, cfg.value_bits)
        past = stale.ModelHistory(cfg.max_delay)
        p_drop = dropout.drop_probabilities(splits, cfg.dropout_p, cfg.dropout_mode)
        prox = cfg.prox_mu if cfg.algorithm == "fedprox" else 0.0

        for r in range(cfg.rounds):
            past.push(global_state)
            participants = dropout.sample_participants(p_drop, rng)
            taus = stale.sample_delays(len(participants), cfg.max_delay, rng)
            updates, weights, sizes, taus_eff, round_bytes, losses = [], [], [], [], 0, []
            for k, tau in zip(participants, taus):
                start, tau_eff = past.get(int(tau))
                set_state(model, start)
                steps = energy.budget_steps(full_steps[k], cfg.compute_fraction, cfg.compute_spread, rng)
                info = local_train(model, data[k], steps, cfg.batch_size, cfg.lr, rng,
                                   prox_mu=prox, global_state=start)
                vec, spec = flatten(delta(get_state(model), start))
                sent, nbytes = comp.compress(int(k), vec)
                updates.append(unflatten(sent, spec))
                weights.append(data[k].n_samples * stale.staleness_weight(tau_eff, cfg.staleness_beta))
                sizes.append(data[k].n_samples)
                taus_eff.append(tau_eff)
                round_bytes += nbytes
                losses.append(info["loss"])
                totals["train_flops"] += energy.train_flops(fpf, info["samples"])
                totals["downlink_bytes"] += dense_bytes
            if updates and sum(weights) > 0:
                # Normalise by sample counts, not by the discounted weights, so a
                # stale update shrinks the step instead of just being re-weighted.
                agg = weighted_average(updates, weights, normaliser=sum(sizes))
                global_state = apply_delta(global_state, agg)
            totals["uplink_bytes"] += round_bytes
            totals["updates_sent"] += len(updates)
            set_state(model, global_state)
            history.append({
                "round": r + 1,
                "val_loss": eval_loss(model, val),
                "train_loss": float(np.mean(losses)) if losses else None,
                "participants": int(len(participants)),
                "mean_staleness": float(np.mean(taus_eff)) if taus_eff else None,
                "uplink_bytes": int(round_bytes),
            })
            if cfg.eval_every and (r + 1) % cfg.eval_every == 0:
                ev = _evaluate(model, cfg, embodiments, cfg.curve_episodes, seed_offset=100)
                curve.append({"round": r + 1, "success_rate": ev["success_rate"]})
            if verbose:
                print(f"  round {r + 1:3d}  val={history[-1]['val_loss']:.4f}  "
                      f"clients={len(participants)}  bytes={round_bytes}", flush=True)
        result["eval"] = _evaluate(model, cfg, embodiments, cfg.eval_episodes)

    result.update({
        "config": cfg.to_dict(),
        "fleet": {
            "heterogeneity_index": heterogeneity_index(splits),
            "zone_weights": [s.zone_weights for s in splits],
            "embodiments": [s.embodiment for s in splits],
            "samples_per_robot": [d.n_samples for d in data],
            "zone_counts": [d.zone_counts for d in data],
            "demos_reused": reused,
        },
        "model": {"n_params": n_params, "flops_per_forward": fpf, "dense_update_bytes": dense_bytes},
        "totals": totals,
        "uplink_bytes_per_update": (totals["uplink_bytes"] / totals["updates_sent"]
                                    if totals["updates_sent"] else None),
        "history": history,
        "curve": curve,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "wall_s": round(time.time() - t0, 1),
    })
    return result
