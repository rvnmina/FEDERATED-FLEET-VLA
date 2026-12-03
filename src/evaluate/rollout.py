"""Closed-loop evaluation: run a policy in the simulator and count successes.

Validation loss says how well the policy imitates the expert on states the
expert visited. Success rate says whether it actually lifts the cube when its
own small mistakes take it to states the expert never visited. Only the
second is the result; the first is a cheap progress signal.

Evaluation is **stratified**: episodes cycle through every embodiment in the
fleet and every table zone, so a policy cannot score well by being good at
the zones that happen to be common in training. The test distribution is the
whole table, for every body.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

from src.fleet.heterogeneity import ZONES, embodiment_name, zone_region
from src.federated.energy import inference_flops
from src.policy.mlp_policy import ChunkedMLPPolicy, ChunkRunner

# Evaluation scenes use a seed range no demonstration ever used.
EVAL_SEED_BASE = 5000


def evaluate_policy(
    policy: ChunkedMLPPolicy,
    embodiments: List[Tuple[str, str | None]],
    n_episodes: int,
    seed: int = 0,
    horizon: int = 100,
    n_action_steps: int = 1,
    half_width: float = 0.15,
) -> Dict:
    from src.fleet.simulator import RobotSim, SimConfig

    t0 = time.time()
    runner = ChunkRunner(policy, n_action_steps)
    sims = {
        emb: RobotSim(SimConfig(task="lift", robot=emb[0], gripper=emb[1],
                                seed=EVAL_SEED_BASE + seed, horizon=horizon + 5))
        for emb in dict.fromkeys(embodiments)
    }
    per_zone: Dict[str, List[int]] = {z: [] for z in ZONES}
    per_emb: Dict[str, List[int]] = {embodiment_name(*e): [] for e in sims}
    steps_to_success, passes = [], []

    for i in range(n_episodes):
        emb = embodiments[i % len(embodiments)]
        zone = ZONES[(i // len(embodiments)) % len(ZONES)]
        sim = sims[emb]
        obs = sim.reset(episode=i, region=zone_region(zone, half_width))
        runner.reset()
        before = runner.forward_passes
        ok = 0
        for t in range(horizon):
            obs, _, done, _ = sim.step(runner.act(obs))
            if sim.is_success():
                ok = 1
                steps_to_success.append(t + 1)
                break
            if done:
                break
        passes.append(runner.forward_passes - before)
        per_zone[zone].append(ok)
        per_emb[embodiment_name(*emb)].append(ok)

    for s in sims.values():
        s.close()
    results = [x for v in per_zone.values() for x in v]
    fpf = policy.flops_per_forward()
    return {
        "success_rate": float(np.mean(results)),
        "successes": int(np.sum(results)),
        "n_episodes": n_episodes,
        "per_zone": {z: float(np.mean(v)) for z, v in per_zone.items() if v},
        "per_embodiment": {e: float(np.mean(v)) for e, v in per_emb.items() if v},
        "mean_steps_to_success": float(np.mean(steps_to_success)) if steps_to_success else None,
        "forward_passes_per_episode": float(np.mean(passes)),
        "inference_flops_per_episode": float(inference_flops(fpf, int(np.sum(passes)))) / n_episodes,
        "n_action_steps": n_action_steps,
        "wall_s": round(time.time() - t0, 2),
    }
