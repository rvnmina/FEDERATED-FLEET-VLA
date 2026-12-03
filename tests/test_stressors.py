"""The four IoT stressors: compression, staleness, dropout, energy."""

import numpy as np
import pytest
import torch

from src.federated.compress import Compressor, index_bytes, payload_bytes, quantise, topk_mask
from src.federated.dropout import drop_probabilities, sample_participants
from src.federated.energy import budget_steps, inference_flops, train_flops
from src.federated.stale import ModelHistory, sample_delays, staleness_weight
from src.fleet.heterogeneity import RobotSplit

# ------------------------------------------------------------------ bandwidth


def test_dense_payload_is_four_bytes_per_parameter():
    assert payload_bytes(1000, 1000, 32) == 4000
    assert payload_bytes(1000, 1000, 16) == 2000


def test_sparse_payload_counts_values_and_cheapest_positions():
    # 10 of 1000 kept: indices (40 B) beat a bitmask (125 B).
    assert payload_bytes(1000, 10, 32) == 40 + 40
    # 500 of 1000 kept: the bitmask (125 B) beats indices (2000 B).
    assert index_bytes(1000, 500) == 125
    assert payload_bytes(1000, 10, 8) == 10 + 40 + 4  # int8 carries one fp32 scale


def test_topk_keeps_the_largest_magnitudes():
    v = torch.tensor([0.1, -5.0, 0.2, 3.0, -0.3])
    assert topk_mask(v, 2).tolist() == [False, True, False, True, False]


def test_error_feedback_loses_nothing_over_time():
    torch.manual_seed(0)
    c = Compressor(density=0.1, error_feedback=True)
    inputs = [torch.randn(100) for _ in range(20)]
    sent = [c.compress(0, x)[0] for x in inputs]
    # Everything ever produced = everything ever sent + what is still owed.
    assert torch.allclose(sum(inputs), sum(sent) + c.residual[0], atol=1e-5)


def test_without_error_feedback_small_entries_are_lost_for_good():
    c = Compressor(density=0.5, error_feedback=False)
    for _ in range(5):
        sent, _ = c.compress(0, torch.tensor([10.0, 0.1]))
        assert sent[1] == 0
    assert c.residual == {}


def test_quantisation_error_is_bounded():
    x = torch.linspace(-1, 1, 101)
    assert (quantise(x, 8) - x).abs().max() <= 1 / 127 / 2 + 1e-6
    assert (quantise(x, 16) - x).abs().max() < 1e-3
    with pytest.raises(ValueError):
        quantise(x, 4)


def test_density_must_be_valid():
    with pytest.raises(ValueError):
        Compressor(density=0)

# ------------------------------------------------------------------ staleness


def test_staleness_weight():
    assert staleness_weight(0, 0.5) == 1.0
    assert staleness_weight(3, 0.5) == pytest.approx(0.5)
    assert staleness_weight(8, 0.0) == 1.0


def test_history_clamps_to_the_oldest_model():
    h = ModelHistory(max_delay=4)
    for i in range(3):
        h.push({"w": torch.tensor([float(i)])})
    state, tau = h.get(4)
    assert tau == 2 and float(state["w"]) == 0.0
    state, tau = h.get(0)
    assert tau == 0 and float(state["w"]) == 2.0


def test_history_stores_copies():
    h = ModelHistory(1)
    s = {"w": torch.tensor([1.0])}
    h.push(s)
    s["w"] += 1
    assert float(h.get(0)[0]["w"]) == 1.0


def test_delays_in_range():
    d = sample_delays(1000, 4, np.random.default_rng(0))
    assert d.min() == 0 and d.max() == 4
    assert sample_delays(5, 0, np.random.default_rng(0)).tolist() == [0] * 5

# ------------------------------------------------------------------ dropout


def splits():
    return [RobotSplit(i, {"near_left": 0.9, "far_left": 0.1} if i % 2 else {"near_left": 0.1, "far_left": 0.9})
            for i in range(4)]


def test_uniform_dropout_probabilities():
    assert drop_probabilities(splits(), 0.3).tolist() == [0.3] * 4


def test_biased_dropout_hits_far_side_robots_harder():
    p = drop_probabilities(splits(), 0.5, "biased", bias=0.8)
    assert p.tolist() == pytest.approx([0.9, 0.1, 0.9, 0.1])
    assert p.mean() == pytest.approx(0.5)


def test_participants_rate():
    rng = np.random.default_rng(0)
    n = sum(len(sample_participants(np.full(10, 0.3), rng)) for _ in range(2000))
    assert n / 20000 == pytest.approx(0.7, abs=0.02)
    assert len(sample_participants(np.ones(5), rng)) == 0


def test_bad_dropout_rejected():
    with pytest.raises(ValueError):
        drop_probabilities(splits(), 1.5)
    with pytest.raises(ValueError):
        drop_probabilities(splits(), 0.5, "random")

# ------------------------------------------------------------------ energy


def test_budget_steps():
    rng = np.random.default_rng(0)
    assert budget_steps(40, 1.0, 0.0, rng) == 40
    assert budget_steps(40, 0.25, 0.0, rng) == 10
    assert budget_steps(40, 0.001, 0.0, rng) == 1  # always at least one step
    jittered = [budget_steps(100, 0.5, 0.5, rng) for _ in range(500)]
    assert 25 <= min(jittered) and max(jittered) <= 75
    with pytest.raises(ValueError):
        budget_steps(10, 0.0, 0.0, rng)


def test_flop_accounting():
    assert train_flops(100, 10) == 3000
    assert inference_flops(100, 7) == 700
