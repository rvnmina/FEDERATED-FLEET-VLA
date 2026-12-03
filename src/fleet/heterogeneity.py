"""Non-IID fleets: give each robot a different slice of the world.

Two kinds of heterogeneity are modelled, because a real fleet has both:

1. **Spatial (data) skew.** The table is split into ``ZONES`` (a 2x2 grid of
   quadrants). Each robot draws its episodes from the zones with its own
   probability vector, sampled from a symmetric Dirichlet(alpha). This is the
   robot analogue of the label skew used in federated-learning benchmarks:
   a warehouse robot that only ever picks from the left shelf.

   alpha -> 0      every robot sees one zone only   (maximally non-IID)
   alpha = 1       uniform over the probability simplex (mild skew)
   alpha -> inf    every robot sees all zones equally (IID)

2. **Embodiment skew.** Each robot can have a different arm and gripper
   (``EMBODIMENTS``). Unlike data skew there may be no single policy that is
   optimal for every body, which is why it is studied separately.

Nothing here touches the simulator or the policy; the split is pure data, so
sweeps over alpha or over fleet composition are a YAML change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# 2x2 grid of table quadrants. robosuite's table frame: +x points away from
# the robot base, +y points to the robot's left.
ZONES: Tuple[str, ...] = ("near_right", "near_left", "far_right", "far_left")

# (arm, gripper) pairs. None = the arm's default gripper. Every pair here
# was checked: the scripted expert lifts the cube in 100% of episodes.
EMBODIMENTS: Tuple[Tuple[str, str | None], ...] = (
    ("Panda", None),
    ("IIWA", "PandaGripper"),
    ("UR5e", "PandaGripper"),
    ("Kinova3", "PandaGripper"),
    ("Panda", "Robotiq140Gripper"),
    ("Panda", "RethinkGripper"),
    ("IIWA", None),
)


def embodiment_name(robot: str, gripper: str | None) -> str:
    return f"{robot}+{gripper or 'default'}"


def zone_region(zone: str, half_width: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """(x_range, y_range) of one quadrant of the square [-hw, hw]^2."""
    if zone not in ZONES:
        raise ValueError(f"unknown zone {zone!r}; choose from {ZONES}")
    near = zone.startswith("near")
    right = zone.endswith("right")
    x = (-half_width, 0.0) if near else (0.0, half_width)
    y = (-half_width, 0.0) if right else (0.0, half_width)
    return x, y


@dataclass
class RobotSplit:
    """What one robot sees during local training."""

    robot_id: int = 0
    # zone name -> probability of an episode coming from that zone (sums to 1)
    zone_weights: Dict[str, float] = field(default_factory=dict)
    n_episodes: int = 25
    robot: str = "Panda"
    gripper: str | None = None

    @property
    def dominant_zone(self) -> str:
        return max(self.zone_weights, key=self.zone_weights.get)  # type: ignore[arg-type]

    @property
    def embodiment(self) -> str:
        return embodiment_name(self.robot, self.gripper)

    def zone_counts(self, rng: np.random.Generator) -> Dict[str, int]:
        """How many of this robot's episodes come from each zone."""
        zones = list(self.zone_weights)
        p = np.array([self.zone_weights[z] for z in zones], dtype=float)
        counts = rng.multinomial(self.n_episodes, p / p.sum())
        return {z: int(c) for z, c in zip(zones, counts)}


def _check(n_robots: int) -> None:
    if n_robots < 1:
        raise ValueError(f"n_robots must be >= 1, got {n_robots}")


def dirichlet_split(
    n_robots: int,
    alpha: float = 1.0,
    n_episodes_per_robot: int = 25,
    seed: int = 0,
    zones: Tuple[str, ...] = ZONES,
) -> List[RobotSplit]:
    """Draw one zone distribution per robot from Dirichlet(alpha, ..., alpha)."""
    _check(n_robots)
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    # A local generator: drawing a split never disturbs any other random stream.
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet(np.full(len(zones), alpha), size=n_robots)
    # Very small alpha can underflow some entries to exactly 0; that is a
    # legitimate "this robot never sees that zone", so it is kept.
    return [
        RobotSplit(
            robot_id=i,
            zone_weights={z: float(raw[i, j]) for j, z in enumerate(zones)},
            n_episodes=n_episodes_per_robot,
        )
        for i in range(n_robots)
    ]


def uniform_split(
    n_robots: int,
    n_episodes_per_robot: int = 25,
    zones: Tuple[str, ...] = ZONES,
) -> List[RobotSplit]:
    """IID control: every robot sees every zone equally."""
    _check(n_robots)
    w = 1.0 / len(zones)
    return [
        RobotSplit(robot_id=i, zone_weights={z: w for z in zones}, n_episodes=n_episodes_per_robot)
        for i in range(n_robots)
    ]


def make_split(
    n_robots: int,
    alpha: float | None,
    n_episodes_per_robot: int,
    seed: int,
) -> List[RobotSplit]:
    """``alpha=None`` means IID (uniform_split); anything else is Dirichlet."""
    if alpha is None:
        return uniform_split(n_robots, n_episodes_per_robot)
    return dirichlet_split(n_robots, alpha, n_episodes_per_robot, seed)


def assign_embodiments(
    splits: List[RobotSplit],
    mode: str = "same",
    embodiments: Tuple[Tuple[str, str | None], ...] = EMBODIMENTS,
) -> List[RobotSplit]:
    """Give every robot a body. ``same``: all the first embodiment.
    ``mixed``: round-robin through ``embodiments``."""
    if mode not in ("same", "mixed"):
        raise ValueError(f"mode must be 'same' or 'mixed', got {mode!r}")
    for i, s in enumerate(splits):
        robot, gripper = embodiments[0] if mode == "same" else embodiments[i % len(embodiments)]
        s.robot, s.gripper = robot, gripper
    return splits


def heterogeneity_index(splits: List[RobotSplit]) -> float:
    """Mean total-variation distance between each robot and the fleet average.

    0 = IID fleet; approaches 1 - 1/len(zones) when every robot sees a
    single zone. A one-number summary of how non-IID a split really is,
    because a given alpha produces different skew on different seeds.
    """
    zones = list(splits[0].zone_weights)
    P = np.array([[s.zone_weights[z] for z in zones] for s in splits])
    mean = P.mean(axis=0)
    return float(0.5 * np.abs(P - mean).sum(axis=1).mean())


def describe_fleet(splits: List[RobotSplit]) -> str:
    """One line per robot, for logs."""
    lines = []
    for s in splits:
        parts = "  ".join(f"{z}={w:.2f}" for z, w in s.zone_weights.items())
        lines.append(f"Robot {s.robot_id} [{s.embodiment}]: {parts}  ({s.n_episodes} eps)")
    return "\n".join(lines)
