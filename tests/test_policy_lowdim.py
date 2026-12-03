"""Low-dim observation vector and the chunked MLP policy."""

import numpy as np
import pytest
import torch

from src.policy.lowdim import GRIPPER_DIM, OBS_DIM, canonical_quat, lowdim_features, pad_gripper
from src.policy.mlp_policy import ChunkedMLPPolicy, ChunkRunner, bc_loss


def fake_obs(quat=(1.0, 0.0, 0.0, 0.0), grip=(0.02, -0.02)):
    return {
        "robot0_eef_pos": np.array([-0.1, 0.0, 1.0]),
        "robot0_eef_quat": np.array(quat),
        "robot0_gripper_qpos": np.array(grip),
        "cube_pos": np.array([0.05, -0.05, 0.82]),
        "gripper_to_cube_pos": np.array([0.15, -0.05, -0.18]),
    }


def test_feature_vector_shape_and_dtype():
    f = lowdim_features(fake_obs())
    assert f.shape == (OBS_DIM,) and f.dtype == np.float32


def test_quaternion_sign_is_canonical():
    # q and -q are the same rotation and must give the same features.
    a = lowdim_features(fake_obs(quat=(1.0, 0.01, 0.0, 0.0)))
    b = lowdim_features(fake_obs(quat=(-1.0, -0.01, 0.0, 0.0)))
    assert np.allclose(a, b)
    assert canonical_quat(np.array([-1.0, 0, 0, 0]))[0] == 1.0


def test_gripper_padding_makes_every_body_the_same_length():
    two = lowdim_features(fake_obs(grip=(0.02, -0.02)))
    six = lowdim_features(fake_obs(grip=(0.1, 0.2, 0.3, 0.1, 0.2, 0.3)))
    assert two.shape == six.shape
    assert pad_gripper(np.ones(2)).tolist() == [1, 1] + [0] * (GRIPPER_DIM - 2)


def test_policy_outputs_bounded_chunks():
    p = ChunkedMLPPolicy(chunk=5)
    out = p(torch.randn(3, OBS_DIM) * 50)
    assert out.shape == (3, 5, 7)
    assert out.abs().max() <= 1.0


def test_flop_count_matches_layer_sizes():
    p = ChunkedMLPPolicy(obs_dim=10, action_dim=2, chunk=3, hidden=4, depth=1)
    assert p.flops_per_forward() == 2 * (10 * 4 + 4 * 6)


def test_bc_loss_zero_on_own_prediction():
    p = ChunkedMLPPolicy()
    x = torch.randn(4, OBS_DIM)
    with torch.no_grad():
        y = p(x)
        assert float(bc_loss(p, x, y)) == pytest.approx(0.0, abs=1e-12)


def test_runner_queries_once_per_n_action_steps():
    p = ChunkedMLPPolicy(chunk=8)
    r = ChunkRunner(p, n_action_steps=4)
    for _ in range(8):
        a = r.act(fake_obs())
        assert a.shape == (7,)
    assert r.forward_passes == 2
    r.reset()
    r.act(fake_obs())
    assert r.forward_passes == 3


def test_runner_rejects_steps_longer_than_chunk():
    with pytest.raises(ValueError):
        ChunkRunner(ChunkedMLPPolicy(chunk=4), n_action_steps=5)
