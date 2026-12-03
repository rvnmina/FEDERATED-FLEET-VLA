"""SmolVLA federated client plumbing, tested with a stand-in policy.

The real 450M checkpoint cannot be downloaded in CI; the stub reproduces the
parts of LeRobot's interface the client touches (``config.chunk_size``,
``forward(batch) -> (loss, info)``, trainable parameters, ``_tokenize``).
"""

import types

import numpy as np
import torch

from src.policy.obs_adapter import Feature, build_features
from src.policy.smolvla_client import SmolVLAClient, VisualEpisode, make_batch

CAMS = ("agentview", "robot0_eye_in_hand")


def episode(T=6, H=8):
    rng = np.random.default_rng(T)
    return VisualEpisode({c: rng.integers(0, 255, (T, H, H, 3), dtype=np.uint8) for c in CAMS},
                         rng.normal(size=(T, 9)).astype(np.float32),
                         rng.uniform(-1, 1, (T, 7)).astype(np.float32))


def test_make_batch_shapes_and_padding_mask():
    eps = [episode(6), episode(4)]
    b = make_batch(eps, [(0, 0), (1, 3)], chunk_size=5, cameras=CAMS)
    assert b["observation.images.agentview"].shape == (2, 3, 8, 8)
    assert 0.0 <= float(b["observation.images.agentview"].min()) <= float(b["observation.images.agentview"].max()) <= 1.0
    assert b["observation.state"].shape == (2, 9)
    assert b["action"].shape == (2, 5, 7)
    # episode 1 has 4 steps; from t=3 only one real action remains
    assert b["action_is_pad"][1].tolist() == [False, True, True, True, True]
    assert torch.equal(b["action"][1, 4], torch.from_numpy(eps[1].actions[3]))


class StubPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(chunk_size=5)
        self.head = torch.nn.Linear(9, 7)
        self.frozen = torch.nn.Linear(2, 2)
        self.frozen.requires_grad_(False)
        self.seen = []

    def forward(self, batch):
        self.seen.append(sorted(batch))
        pred = self.head(batch["observation.state"]).unsqueeze(1)
        mask = (~batch["action_is_pad"]).unsqueeze(-1).float()
        loss = (((pred - batch["action"]) ** 2) * mask).sum() / mask.sum()
        return loss, {}


def test_local_train_updates_only_trainable_params():
    pol = StubPolicy()
    wrapper = types.SimpleNamespace(
        policy=pol, cfg=types.SimpleNamespace(device="cpu"),
        _tokenize=lambda t: (torch.ones(1, 6, dtype=torch.long), torch.ones(1, 6, dtype=torch.bool)))
    frozen_before = pol.frozen.weight.clone()
    head_before = pol.head.weight.clone()
    c = SmolVLAClient(wrapper, [episode(6), episode(7)], CAMS, "Pick up the red cube.")
    info = c.local_train(steps=3, batch_size=2, lr=1e-2, rng=np.random.default_rng(0))
    assert info["steps"] == 3 and np.isfinite(info["loss"])
    assert torch.equal(pol.frozen.weight, frozen_before)
    assert not torch.equal(pol.head.weight, head_before)
    assert "observation.language.tokens" in pol.seen[0] and "action_is_pad" in pol.seen[0]


def test_build_features_have_type_and_shape_attributes():
    inp, out = build_features(CAMS, 128, 7)
    ft = inp["observation.images.agentview"]
    # LeRobot reads ft.type / ft.shape as attributes - dicts would crash it.
    assert getattr(ft, "shape") == (3, 128, 128)
    assert str(getattr(ft, "type")).endswith("VISUAL")
    assert out["action"].shape == (7,)
    assert isinstance(Feature("STATE", (9,)).shape, tuple)
