"""Day 8: non-IID fleet splits."""

import numpy as np
import pytest

from src.fleet.heterogeneity import (EMBODIMENTS, ZONES, RobotSplit, assign_embodiments,
                                     describe_fleet, dirichlet_split, heterogeneity_index,
                                     make_split, uniform_split, zone_region)


def test_returns_one_split_per_robot_in_order():
    s = dirichlet_split(5, alpha=0.5)
    assert [x.robot_id for x in s] == list(range(5))


def test_weights_cover_every_zone_and_sum_to_one():
    for s in dirichlet_split(6, alpha=0.3, seed=7):
        assert set(s.zone_weights) == set(ZONES)
        assert abs(sum(s.zone_weights.values()) - 1) < 1e-9


def test_seed_is_reproducible_and_matters():
    a = dirichlet_split(3, 0.5, seed=1)
    b = dirichlet_split(3, 0.5, seed=1)
    c = dirichlet_split(3, 0.5, seed=2)
    assert all(x.zone_weights == y.zone_weights for x, y in zip(a, b))
    assert any(x.zone_weights != y.zone_weights for x, y in zip(a, c))


def test_small_alpha_specialises_robots():
    # The executable form of "alpha -> 0 gives each robot one zone". Averaged
    # over robots: a single draw can still split ~80/20 between two zones.
    dominant = [max(s.zone_weights.values()) for s in dirichlet_split(64, alpha=0.01, seed=0)]
    assert np.mean(dominant) > 0.95


def test_large_alpha_is_nearly_uniform():
    for s in dirichlet_split(8, alpha=1000, seed=0):
        assert all(abs(w - 0.25) < 0.05 for w in s.zone_weights.values())


def test_heterogeneity_index_orders_alphas():
    iid = heterogeneity_index(uniform_split(8))
    mild = heterogeneity_index(dirichlet_split(8, 10.0, seed=0))
    harsh = heterogeneity_index(dirichlet_split(8, 0.05, seed=0))
    assert iid == pytest.approx(0.0)
    assert iid < mild < harsh <= 0.75


def test_make_split_none_means_iid():
    assert heterogeneity_index(make_split(4, None, 10, 0)) == pytest.approx(0.0)


@pytest.mark.parametrize("bad", [0, -1.0])
def test_alpha_must_be_positive(bad):
    with pytest.raises(ValueError, match="alpha"):
        dirichlet_split(2, alpha=bad)


def test_zero_robots_rejected():
    with pytest.raises(ValueError, match="n_robots"):
        uniform_split(0)


def test_zone_counts_sum_to_episodes():
    s = dirichlet_split(1, 0.5, n_episodes_per_robot=25, seed=3)[0]
    counts = s.zone_counts(np.random.default_rng(0))
    assert sum(counts.values()) == 25


def test_zone_regions_tile_the_table():
    hw = 0.15
    regions = [zone_region(z, hw) for z in ZONES]
    area = sum((x[1] - x[0]) * (y[1] - y[0]) for x, y in regions)
    assert area == pytest.approx((2 * hw) ** 2)
    assert zone_region("far_left", hw) == ((0.0, hw), (0.0, hw))
    with pytest.raises(ValueError):
        zone_region("middle", hw)


def test_embodiment_assignment():
    same = assign_embodiments(uniform_split(3), "same")
    assert {s.embodiment for s in same} == {"Panda+default"}
    mixed = assign_embodiments(uniform_split(len(EMBODIMENTS)), "mixed")
    assert len({s.embodiment for s in mixed}) == len(EMBODIMENTS)


def test_dominant_zone_and_description():
    s = RobotSplit(robot_id=2, zone_weights={"near_left": 0.2, "far_right": 0.8})
    assert s.dominant_zone == "far_right"
    assert "Robot 2" in describe_fleet([s]) and "far_right=0.80" in describe_fleet([s])
