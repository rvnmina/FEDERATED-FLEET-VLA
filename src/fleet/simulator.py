"""Single-robot robosuite environment with reproducible, seeded episodes.

One ``RobotSim`` is one robot. A fleet is just N of these, each with its own
embodiment (arm + gripper) and its own region of the table where objects
appear.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import robosuite as suite

# robosuite prints an INFO line for every controller it loads; a fleet of 16
# robots would bury our own output.
logging.getLogger("robosuite_logs").setLevel(logging.WARNING)

# Our short task names -> robosuite environment names.
TASKS = {
    "lift": "Lift",
    "stack": "Stack",
    "door": "Door",
    "nut_assembly": "NutAssemblySquare",
}


@dataclass
class SimConfig:
    task: str = "lift"
    robot: str = "Panda"
    seed: int = 0
    horizon: int = 500            # max steps per episode
    control_freq: int = 20        # policy steps per simulated second
    use_camera_obs: bool = False  # True when SmolVLA needs images (Day 6+)
    camera_names: tuple[str, ...] = ("agentview", "robot0_eye_in_hand")
    camera_size: int = 128
    gripper: str | None = None    # None = the arm's default gripper
    # Half-width (metres) of the square the cube is spawned in, centred on
    # the table. None keeps robosuite's default (+-3 cm), which is too small
    # for spatial heterogeneity to mean anything.
    placement_half_width: float | None = None


class RobotSim:
    """Thin wrapper over ``robosuite.make`` with per-episode seeding."""

    def __init__(self, cfg: SimConfig):
        if cfg.task not in TASKS:
            raise ValueError(f"unknown task {cfg.task!r}; choose from {sorted(TASKS)}")
        self.cfg = cfg
        extra = {"gripper_types": cfg.gripper} if cfg.gripper else {}
        self.env = suite.make(
            TASKS[cfg.task],
            robots=cfg.robot,
            has_renderer=False,
            has_offscreen_renderer=cfg.use_camera_obs,
            use_camera_obs=cfg.use_camera_obs,
            camera_names=list(cfg.camera_names),
            camera_heights=cfg.camera_size,
            camera_widths=cfg.camera_size,
            horizon=cfg.horizon,
            control_freq=cfg.control_freq,
            reward_shaping=True,
            seed=cfg.seed,
            **extra,
        )
        if cfg.placement_half_width is not None:
            r = cfg.placement_half_width
            self.set_placement_region((-r, r), (-r, r))

    @property
    def action_dim(self) -> int:
        return self.env.action_dim

    def episode_seed(self, episode: int) -> int:
        """Seed for one episode; distinct per (run seed, episode)."""
        return self.cfg.seed * 1_000_000 + episode

    def set_placement_region(self, x_range, y_range) -> None:
        """Restrict where the object spawns, relative to the table centre.

        The sampler reads its ranges at sample time, so changing them between
        resets is enough; no environment rebuild is needed.
        """
        sampler = getattr(self.env, "placement_initializer", None)
        if sampler is None or not hasattr(sampler, "x_range"):
            raise ValueError(f"task {self.cfg.task!r} has no single uniform placement sampler")
        sampler.x_range = [float(x_range[0]), float(x_range[1])]
        sampler.y_range = [float(y_range[0]), float(y_range[1])]

    def reset(self, episode: int, region=None) -> dict:
        """Start episode ``episode``; ``region`` = ((x0, x1), (y0, y1)) or None."""
        if region is not None:
            self.set_placement_region(*region)
        # robosuite's placement sampler holds a reference to env.rng,
        # so reseed that same Generator in place instead of replacing it.
        fresh = np.random.default_rng(self.episode_seed(episode))
        self.env.rng.bit_generator.state = fresh.bit_generator.state
        return self.env.reset()

    def step(self, action: np.ndarray):
        return self.env.step(action)

    def is_success(self) -> bool:
        return bool(self.env._check_success())

    def close(self) -> None:
        self.env.close()
