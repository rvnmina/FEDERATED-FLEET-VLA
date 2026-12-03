"""
run_rollout.py  -  Run SmolVLA on a robosuite task and log results.

Day 7 deliverable: first end-to-end rollout on one manipulation task,
logging success rate and per-step wall time.

Usage:
    python -m scripts.run_rollout --config configs/smolvla_lift.yaml

Zero-shot success is expected to be ~0: the base checkpoint was pretrained on
other robots and cameras. The number that matters here is the median
per-step wall time - the inference-latency baseline for the energy axis.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import src.utils.headless  # noqa: F401
from src.fleet.simulator import RobotSim
from src.policy.smolvla_wrapper import PolicyConfig, SmolVLAWrapper
from src.utils.config import RunConfig
from src.utils.instrument import RunLogger


def build_policy(cfg: RunConfig) -> SmolVLAWrapper:
    """Load SmolVLA and retarget it to the robosuite robot."""
    wrapper = SmolVLAWrapper(PolicyConfig(checkpoint=cfg.checkpoint, device=cfg.device))
    wrapper.load()
    wrapper.configure_for_env(
        cameras=cfg.cameras,
        image_size=cfg.camera_size,
        action_dim=7,            # OSC_POSE: 6 Cartesian + 1 gripper
        n_action_steps=cfg.n_action_steps,
    )
    return wrapper


def run_episode(sim: RobotSim, policy: SmolVLAWrapper, task_prompt: str,
                horizon: int, episode: int, log: RunLogger) -> dict:
    """Run one episode and return its metrics."""
    obs = sim.reset(episode=episode)   # reset() needs the episode index for seeding
    policy.reset()                     # clear the previous episode's action queue

    step_times, total_reward, success, steps = [], 0.0, False, 0
    for step in range(horizon):
        t0 = time.perf_counter()
        action = policy.select_action(obs, task_prompt)
        step_times.append(time.perf_counter() - t0)

        obs, reward, done, _ = sim.step(np.clip(action, -1.0, 1.0))
        total_reward += float(reward)
        steps = step + 1
        # robosuite never puts "is_success" in info; ask the environment.
        if sim.is_success():
            success = True
            break
        if done:
            break

    metrics = {
        "episode": episode,
        "steps": steps,
        "total_reward": total_reward,
        "success": float(success),
        "mean_step_s": float(np.mean(step_times)),
        "median_step_s": float(np.median(step_times)),
    }
    log.log(phase="episode", **metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="SmolVLA rollout")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = RunConfig.from_yaml(args.config)
    run_dir = Path(cfg.run_dir)

    print(f"Loading policy from {cfg.checkpoint} ...")
    policy = build_policy(cfg)
    print("Policy loaded.")

    # Build the simulator once; reset(episode) gives every episode its own seed.
    sim = RobotSim(cfg.sim_config())
    results = []
    with RunLogger(run_dir, seed=cfg.seed, extra={"config": args.config}) as log:
        for ep in range(cfg.n_episodes):
            print(f"Episode {ep + 1}/{cfg.n_episodes} ...", end=" ", flush=True)
            m = run_episode(sim, policy, cfg.task_prompt, cfg.horizon, ep, log)
            results.append(m)
            print(f"reward={m['total_reward']:.1f}  success={m['success']:.0f}  "
                  f"median_step={m['median_step_s']:.3f}s")
    sim.close()

    successes = [r["success"] for r in results]
    step_times = [r["median_step_s"] for r in results]
    print(f"\n{'=' * 40}")
    print(f"Success rate: {np.mean(successes):.0%}  ({int(sum(successes))}/{len(successes)})")
    print(f"Median step time: {np.median(step_times):.3f}s")

    out_path = run_dir / "rollout_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
