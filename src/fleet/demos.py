"""Demonstration pools and per-robot datasets.

The fleet is built the way federated-learning benchmarks partition CIFAR:
first collect a *pool* of demonstrations for every (embodiment, zone) pair,
then hand each robot a private subset according to its Dirichlet zone
weights. Collecting once and partitioning many times is what makes an
alpha sweep cheap: changing alpha re-partitions, it does not re-simulate.

Two details that decide whether behaviour cloning works at all:

* **DART-style noise.** The executed action is the expert action plus
  Gaussian noise, but the *label* stays the clean expert action. The policy
  therefore sees states slightly off the expert's path and learns how to get
  back - the standard cure for compounding error in imitation learning.
* **Only successful episodes are kept.** A failed demonstration teaches
  failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.fleet.expert import LiftExpert
from src.fleet.heterogeneity import ZONES, RobotSplit, zone_region
from src.policy.lowdim import OBS_DIM, lowdim_features

ACTION_DIM = 7


@dataclass
class Episode:
    obs: np.ndarray       # (T, OBS_DIM) float32
    actions: np.ndarray   # (T, ACTION_DIM) float32, clean expert labels
    zone: str


def collect_episode(sim, expert: LiftExpert, episode: int, region, noise: float,
                    rng: np.random.Generator, horizon: int, tail: int = 5) -> Episode | None:
    """Roll out the expert once; return the episode if it succeeded."""
    obs = sim.reset(episode=episode, region=region)
    expert.reset()
    O, A = [], []
    after = None  # steps recorded since success
    for _ in range(horizon):
        a = expert.act(obs)
        O.append(lowdim_features(obs))
        A.append(a.astype(np.float32))
        executed = a.copy()
        executed[:3] = np.clip(executed[:3] + rng.normal(0.0, noise, 3), -1.0, 1.0)
        obs, _, done, _ = sim.step(executed)
        if after is None and sim.is_success():
            after = 0
        if after is not None:
            after += 1
            if after > tail:  # a few post-success steps teach "keep holding it up"
                break
        if done:
            break
    if after is None:
        return None
    return Episode(np.stack(O), np.stack(A), zone="")


def collect_pool(robot: str, gripper: str | None, zone: str, n_episodes: int, seed: int,
                 half_width: float = 0.15, noise_max: float = 0.3, horizon: int = 120,
                 max_attempts_factor: int = 3) -> List[Episode]:
    """``n_episodes`` successful expert demos for one (embodiment, zone)."""
    from src.fleet.simulator import RobotSim, SimConfig  # robosuite import is heavy

    sim = RobotSim(SimConfig(task="lift", robot=robot, gripper=gripper, seed=seed,
                             horizon=horizon + 10, control_freq=20))
    region = zone_region(zone, half_width)
    rng = np.random.default_rng([seed, ZONES.index(zone)])
    expert = LiftExpert()
    out: List[Episode] = []
    zi = ZONES.index(zone)
    for k in range(n_episodes * max_attempts_factor):
        if len(out) == n_episodes:
            break
        ep = collect_episode(sim, expert, episode=zi * 100_000 + k, region=region,
                             noise=float(rng.uniform(0.0, noise_max)), rng=rng, horizon=horizon)
        if ep is not None:
            ep.zone = zone
            out.append(ep)
    sim.close()
    return out


def save_pool(path: str | Path, episodes: List[Episode]) -> None:
    lens = np.array([len(e.obs) for e in episodes], dtype=np.int64)
    np.savez_compressed(
        path,
        obs=np.concatenate([e.obs for e in episodes]),
        actions=np.concatenate([e.actions for e in episodes]),
        lengths=lens,
        zones=np.array([e.zone for e in episodes]),
    )


def load_pool(path: str | Path) -> List[Episode]:
    d = np.load(path, allow_pickle=False)
    starts = np.concatenate([[0], np.cumsum(d["lengths"])[:-1]])
    return [
        Episode(d["obs"][s:s + n], d["actions"][s:s + n], str(z))
        for s, n, z in zip(starts, d["lengths"], d["zones"])
    ]


def load_pools(demo_dir: str | Path, split: str, embodiments=None) -> Dict[str, Dict[str, List[Episode]]]:
    """``{embodiment: {zone: [Episode, ...]}}`` from ``<demo_dir>/<split>/*.npz``."""
    pools: Dict[str, Dict[str, List[Episode]]] = {}
    for f in sorted(Path(demo_dir, split).glob("*__*.npz")):
        emb, zone = f.stem.split("__")
        if embodiments is not None and emb not in embodiments:
            continue
        pools.setdefault(emb, {})[zone] = load_pool(f)
    if not pools:
        raise FileNotFoundError(f"no demo pools in {Path(demo_dir, split)}; run scripts.collect_demos")
    return pools


def chunk_targets(actions: np.ndarray, chunk: int) -> np.ndarray:
    """(T, A) -> (T, chunk, A): for step t, actions t..t+chunk-1.

    Past the end of the episode the last action is repeated - the robot keeps
    doing what it was doing (here: holding the cube up).
    """
    T = len(actions)
    idx = np.minimum(np.arange(T)[:, None] + np.arange(chunk)[None, :], T - 1)
    return actions[idx]


@dataclass
class ClientData:
    obs: np.ndarray       # (N, OBS_DIM)
    target: np.ndarray    # (N, chunk, ACTION_DIM)
    n_episodes: int
    zone_counts: Dict[str, int]

    @property
    def n_samples(self) -> int:
        return len(self.obs)


def episodes_to_data(episodes: List[Episode], chunk: int) -> ClientData:
    if not episodes:
        return ClientData(np.zeros((0, OBS_DIM), np.float32),
                          np.zeros((0, chunk, ACTION_DIM), np.float32), 0, {})
    counts: Dict[str, int] = {}
    for e in episodes:
        counts[e.zone] = counts.get(e.zone, 0) + 1
    return ClientData(
        obs=np.concatenate([e.obs for e in episodes]).astype(np.float32),
        target=np.concatenate([chunk_targets(e.actions, chunk) for e in episodes]).astype(np.float32),
        n_episodes=len(episodes),
        zone_counts=counts,
    )


class PoolIndex:
    """Hands out demos from per-(embodiment, zone) pools without reuse.

    Two robots never receive the same episode: on a real fleet two machines do
    not share an experience. If a zone runs dry (possible at tiny alpha, where
    several robots specialise in the same zone) we sample with replacement and
    count it, so the report can say how often that happened.
    """

    def __init__(self, pools: Dict[str, Dict[str, List[Episode]]], seed: int):
        self.pools = pools  # embodiment -> zone -> episodes
        self.rng = np.random.default_rng(seed)
        self.order = {
            (emb, z): list(self.rng.permutation(len(eps)))
            for emb, zones in pools.items() for z, eps in zones.items()
        }
        self.reused = 0

    def take(self, embodiment: str, zone: str, n: int) -> List[Episode]:
        eps = self.pools[embodiment][zone]
        order = self.order[(embodiment, zone)]
        out = []
        for _ in range(n):
            if order:
                out.append(eps[order.pop()])
            else:
                out.append(eps[int(self.rng.integers(len(eps)))])
                self.reused += 1
        return out


def build_client_datasets(splits: List[RobotSplit], pools, chunk: int, seed: int):
    """One ``ClientData`` per robot, following its zone weights and body."""
    index = PoolIndex(pools, seed)
    rng = np.random.default_rng([seed, 7])
    data = []
    for s in splits:
        eps: List[Episode] = []
        for zone, n in s.zone_counts(rng).items():
            if n:
                eps += index.take(s.embodiment, zone, n)
        data.append(episodes_to_data(eps, chunk))
    return data, index.reused
