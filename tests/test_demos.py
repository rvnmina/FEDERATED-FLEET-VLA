"""Demo pools, chunk targets and per-robot partitioning (no simulator needed)."""

import numpy as np

from src.fleet.demos import (Episode, PoolIndex, build_client_datasets, chunk_targets,
                             episodes_to_data, load_pool, save_pool)
from src.fleet.heterogeneity import ZONES, assign_embodiments, dirichlet_split
from src.policy.lowdim import OBS_DIM


def ep(T, zone, val=0.0):
    a = np.arange(T * 7, dtype=np.float32).reshape(T, 7)
    return Episode(np.full((T, OBS_DIM), val, np.float32), a, zone)


def test_chunk_targets_shift_and_repeat_last():
    a = np.arange(4, dtype=np.float32)[:, None].repeat(7, 1)
    t = chunk_targets(a, 3)
    assert t.shape == (4, 3, 7)
    assert t[0, :, 0].tolist() == [0, 1, 2]
    assert t[3, :, 0].tolist() == [3, 3, 3]  # past the end: hold the last action


def test_save_load_roundtrip(tmp_path):
    eps = [ep(5, "near_left", 1.0), ep(3, "far_right", 2.0)]
    save_pool(tmp_path / "p.npz", eps)
    back = load_pool(tmp_path / "p.npz")
    assert [len(e.obs) for e in back] == [5, 3]
    assert [e.zone for e in back] == ["near_left", "far_right"]
    assert np.array_equal(back[1].actions, eps[1].actions)


def test_pool_index_never_gives_the_same_episode_twice():
    pools = {"Panda+default": {"near_left": [ep(2, "near_left", float(i)) for i in range(5)]}}
    idx = PoolIndex(pools, seed=0)
    got = idx.take("Panda+default", "near_left", 5)
    assert sorted(float(e.obs[0, 0]) for e in got) == [0, 1, 2, 3, 4]
    assert idx.reused == 0
    idx.take("Panda+default", "near_left", 2)
    assert idx.reused == 2


def test_client_datasets_follow_zone_weights():
    pools = {"Panda+default": {z: [ep(4, z) for _ in range(60)] for z in ZONES}}
    splits = assign_embodiments(dirichlet_split(4, alpha=0.01, n_episodes_per_robot=20, seed=0))
    data, reused = build_client_datasets(splits, pools, chunk=3, seed=0)
    assert reused == 0
    for s, d in zip(splits, data):
        assert d.n_episodes == 20 and d.n_samples == 80
        assert d.target.shape == (80, 3, 7)
        # alpha = 0.01: (almost) all of a robot's demos come from its dominant zone
        assert d.zone_counts.get(s.dominant_zone, 0) >= 18


def test_empty_dataset_is_well_formed():
    d = episodes_to_data([], chunk=4)
    assert d.n_samples == 0 and d.target.shape == (0, 4, 7)
