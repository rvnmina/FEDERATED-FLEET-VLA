"""End-to-end with the real simulator: expert, demo collection, runner, evaluation.

Slow-ish (~1 min); skipped automatically where robosuite is not installed.
"""

import numpy as np
import pytest

pytest.importorskip("robosuite")

import src.utils.headless  # noqa: E402,F401
from src.federated.config import FedConfig  # noqa: E402
from src.federated.runner import run  # noqa: E402
from src.fleet.demos import collect_pool  # noqa: E402
from src.fleet.expert import LiftExpert  # noqa: E402
from src.fleet.heterogeneity import ZONES, zone_region  # noqa: E402
from src.fleet.simulator import RobotSim, SimConfig  # noqa: E402


@pytest.fixture(scope="module")
def pools():
    train = {"Panda+default": {z: collect_pool("Panda", None, z, 3, seed=11) for z in ZONES}}
    val = {"Panda+default": {z: collect_pool("Panda", None, z, 1, seed=12) for z in ZONES}}
    return train, val


@pytest.mark.parametrize("robot,gripper", [("Panda", None), ("UR5e", "PandaGripper")])
def test_expert_lifts_the_cube(robot, gripper):
    sim = RobotSim(SimConfig(robot=robot, gripper=gripper, seed=3, horizon=150))
    expert = LiftExpert()
    wins = 0
    for ep in range(3):
        obs = sim.reset(episode=ep, region=zone_region(ZONES[ep], 0.15))
        expert.reset()
        for _ in range(140):
            obs, _, done, _ = sim.step(expert.act(obs))
            if sim.is_success():
                wins += 1
                break
    sim.close()
    assert wins == 3


def test_placement_region_is_respected():
    sim = RobotSim(SimConfig(seed=0, horizon=10))
    for z in ZONES:
        (x0, x1), (y0, y1) = zone_region(z, 0.15)
        cube = sim.reset(episode=1, region=((x0, x1), (y0, y1)))["cube_pos"]
        assert x0 - 1e-6 <= cube[0] <= x1 + 1e-6 and y0 - 1e-6 <= cube[1] <= y1 + 1e-6
    sim.close()


def test_collected_demos_are_successful_and_well_shaped(pools):
    train, _ = pools
    for z, eps in train["Panda+default"].items():
        assert len(eps) == 3
        for e in eps:
            assert e.zone == z and len(e.obs) == len(e.actions) > 10
            assert np.abs(e.actions).max() <= 1.0


@pytest.mark.parametrize("algorithm", ["fedavg", "centralised", "local"])
def test_runner_end_to_end(pools, algorithm):
    train, val = pools
    cfg = FedConfig(algorithm=algorithm, n_robots=2, episodes_per_robot=3, rounds=2,
                    eval_episodes=2, local_eval_episodes=1, topk_density=0.1, max_delay=1,
                    dropout_p=0.2, compute_fraction=0.5)
    res = run(cfg, train, val)
    assert 0.0 <= res["eval"]["success_rate"] <= 1.0
    assert res["final_val_loss"] > 0
    assert res["totals"]["train_flops"] > 0  # every algorithm accounts for its training compute
    if algorithm == "fedavg":
        assert res["uplink_bytes_per_update"] < res["model"]["dense_update_bytes"]
