"""Day 15-16: FedAvg arithmetic and the parity test.

The parity test is what makes a hand-written FedAvg trustworthy: with one
client and an ideal network, federated training must reproduce plain local
training exactly. If it does not, the bug is in the aggregation code, not in
the science.
"""

import copy

import numpy as np
import pytest
import torch

from src.fleet.demos import ClientData
from src.federated.client import full_round_steps, local_train
from src.federated.compress import Compressor
from src.federated.fedavg import (apply_delta, delta, fedavg_round, flatten, get_state, set_state,
                                  unflatten, weighted_average)
from src.policy.lowdim import OBS_DIM
from src.policy.mlp_policy import ChunkedMLPPolicy


def data(n=200, seed=0):
    g = np.random.default_rng(seed)
    return ClientData(g.normal(size=(n, OBS_DIM)).astype(np.float32),
                      np.tanh(g.normal(size=(n, 4, 7))).astype(np.float32), 10, {})


def test_weighted_average_is_sample_weighted():
    a = {"w": torch.tensor([1.0, 1.0])}
    b = {"w": torch.tensor([3.0, 5.0])}
    out = weighted_average([a, b], [1, 3])
    assert torch.allclose(out["w"], torch.tensor([2.5, 4.0]))
    assert torch.allclose(fedavg_round([a, b], [1, 3])["w"], out["w"])


def test_discounted_weights_shrink_the_step_with_explicit_normaliser():
    a = {"w": torch.tensor([2.0])}
    out = weighted_average([a], [0.5], normaliser=1.0)
    assert torch.allclose(out["w"], torch.tensor([1.0]))


def test_weighted_average_rejects_bad_input():
    with pytest.raises(ValueError):
        weighted_average([], [])
    with pytest.raises(ValueError):
        weighted_average([{"w": torch.zeros(1)}], [0.0])


def test_flatten_roundtrip():
    s = {"a": torch.randn(2, 3), "b": torch.randn(4)}
    v, spec = flatten(s)
    assert v.shape == (10,)
    back = unflatten(v, spec)
    assert all(torch.equal(s[k], back[k]) for k in s)


def test_identical_clients_average_to_themselves():
    d = {"w": torch.randn(5)}
    out = weighted_average([d, copy.deepcopy(d), copy.deepcopy(d)], [3, 1, 7])
    assert torch.allclose(out["w"], d["w"])


def test_parity_one_client_fedavg_equals_local_training():
    torch.manual_seed(0)
    init = ChunkedMLPPolicy(chunk=4)
    d = data()
    steps = full_round_steps(d.n_samples, 1.0, 32)

    # Plain local training: 3 rounds back to back.
    local = copy.deepcopy(init)
    rng = np.random.default_rng(1)
    for _ in range(3):
        local_train(local, d, steps, 32, 1e-3, rng)

    # FedAvg with one client through the full send/aggregate path.
    model = copy.deepcopy(init)
    g = get_state(model)
    comp = Compressor(density=1.0, error_feedback=True)
    rng = np.random.default_rng(1)
    for _ in range(3):
        set_state(model, g)
        local_train(model, d, steps, 32, 1e-3, rng)
        v, spec = flatten(delta(get_state(model), g))
        sent, _ = comp.compress(0, v)
        g = apply_delta(g, weighted_average([unflatten(sent, spec)], [d.n_samples]))

    final = get_state(local)
    # Equal up to float rounding: g + (w - g) is not bit-identical to w, and
    # Adam's per-parameter normalisation amplifies that to ~2e-6.
    assert all(torch.allclose(final[k], g[k], atol=1e-5) for k in g)


def test_local_training_reduces_loss():
    torch.manual_seed(0)
    p = ChunkedMLPPolicy(chunk=4)
    d = data(400)
    rng = np.random.default_rng(0)
    first = local_train(p, d, 5, 64, 1e-3, rng)["loss"]
    later = local_train(p, d, 200, 64, 1e-3, rng)["loss"]
    assert later < first


def test_fedprox_needs_an_anchor():
    with pytest.raises(ValueError):
        local_train(ChunkedMLPPolicy(chunk=4), data(), 2, 32, 1e-3, np.random.default_rng(0), prox_mu=0.1)


def test_fedprox_keeps_client_closer_to_global():
    torch.manual_seed(0)
    init = ChunkedMLPPolicy(chunk=4)
    g = get_state(init)
    d = data(400)
    dist = {}
    for mu in (0.0, 10.0):
        m = copy.deepcopy(init)
        local_train(m, d, 100, 64, 1e-3, np.random.default_rng(0), prox_mu=mu, global_state=g)
        dist[mu] = float(flatten(delta(get_state(m), g))[0].norm())
    assert dist[10.0] < dist[0.0]
