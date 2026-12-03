"""Federated fine-tuning of the real SmolVLA (450M) - runs on your Mac.

The sweeps use the small MLP policy because hundreds of runs must fit on a
CPU. This module answers the questions that need the *real* model's size:

* how many bytes does one SmolVLA client update cost (trainable params only),
* how long does one local training step take on a laptop CPU / Apple GPU,
* how much memory does it need,
* does the same FedAvg + compression code path work on a 450M-parameter model.

It reuses ``src/federated/fedavg.py`` and ``compress.py`` unchanged: the
aggregation code never knew which model it was averaging.

Training batch format (read from LeRobot 0.6.1 ``SmolVLAPolicy.forward``):

    observation.images.<cam>        (B, 3, H, W) float in [0, 1]
    observation.state               (B, 9)
    observation.language.tokens     (B, 48)  + attention_mask (B, 48)
    action                          (B, chunk_size=50, 7)
    action_is_pad                   (B, 50) bool - True past the episode end

``policy.forward(batch)`` returns ``(loss, info)``: the flow-matching loss,
already masked by ``action_is_pad``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from src.policy.obs_adapter import extract_image, extract_state, feature_key


@dataclass
class VisualEpisode:
    images: dict          # camera -> (T, H, W, 3) uint8, already flipped upright
    state: np.ndarray     # (T, 9) float32
    actions: np.ndarray   # (T, 7) float32

    def __len__(self) -> int:
        return len(self.actions)


def collect_visual_episodes(robot: str, n_episodes: int, cameras, image_size: int,
                            seed: int, half_width: float = 0.15, region=None,
                            horizon: int = 120) -> List[VisualEpisode]:
    """Expert demos with camera images, for SmolVLA fine-tuning."""
    import src.utils.headless  # noqa: F401
    from src.fleet.expert import LiftExpert
    from src.fleet.simulator import RobotSim, SimConfig

    sim = RobotSim(SimConfig(task="lift", robot=robot, seed=seed, horizon=horizon + 10,
                             use_camera_obs=True, camera_names=tuple(cameras),
                             camera_size=image_size, placement_half_width=half_width))
    expert, out, k = LiftExpert(), [], 0
    while len(out) < n_episodes and k < 3 * n_episodes:
        obs = sim.reset(episode=k, region=region)
        expert.reset()
        imgs = {c: [] for c in cameras}
        S, A, ok = [], [], False
        for _ in range(horizon):
            a = expert.act(obs)
            for c in cameras:
                imgs[c].append(extract_image(obs, c))
            S.append(extract_state(obs))
            A.append(a.astype(np.float32))
            obs, _, done, _ = sim.step(a)
            if sim.is_success():
                ok = True
                break
            if done:
                break
        if ok:
            out.append(VisualEpisode({c: np.stack(v) for c, v in imgs.items()},
                                     np.stack(S), np.stack(A)))
        k += 1
    sim.close()
    return out


def make_batch(episodes: List[VisualEpisode], picks, chunk_size: int, cameras) -> dict:
    """Build one SmolVLA training batch from (episode, timestep) picks."""
    imgs = {c: [] for c in cameras}
    states, acts, pads = [], [], []
    for e, t in picks:
        ep = episodes[e]
        T = len(ep)
        for c in cameras:
            imgs[c].append(torch.from_numpy(ep.images[c][t]).permute(2, 0, 1).float() / 255.0)
        states.append(torch.from_numpy(ep.state[t]))
        idx = np.arange(t, t + chunk_size)
        acts.append(torch.from_numpy(ep.actions[np.minimum(idx, T - 1)]))
        pads.append(torch.from_numpy(idx >= T))
    batch = {feature_key(c): torch.stack(v) for c, v in imgs.items()}
    batch["observation.state"] = torch.stack(states)
    batch["action"] = torch.stack(acts)
    batch["action_is_pad"] = torch.stack(pads)
    return batch


class SmolVLAClient:
    """One robot's local trainer around a loaded, retargeted ``SmolVLAWrapper``."""

    def __init__(self, wrapper, episodes: List[VisualEpisode], cameras, task_prompt: str):
        self.wrapper = wrapper
        self.episodes = episodes
        self.cameras = tuple(cameras)
        self.task_prompt = task_prompt
        self.n_samples = sum(len(e) for e in episodes)

    def local_train(self, steps: int, batch_size: int, lr: float, rng: np.random.Generator) -> dict:
        policy = self.wrapper.policy
        chunk = policy.config.chunk_size
        tokens, mask = self.wrapper._tokenize(self.task_prompt)
        params = [p for p in policy.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr)
        all_picks = [(e, t) for e, ep in enumerate(self.episodes) for t in range(len(ep))]
        policy.train()
        losses, step_s = [], []
        for _ in range(steps):
            picks = [all_picks[i] for i in rng.choice(len(all_picks), size=batch_size, replace=False)]
            batch = make_batch(self.episodes, picks, chunk, self.cameras)
            batch["observation.language.tokens"] = tokens.expand(batch_size, -1)
            batch["observation.language.attention_mask"] = mask.expand(batch_size, -1)
            batch = {k: v.to(self.wrapper.cfg.device) for k, v in batch.items()}
            t0 = time.perf_counter()
            loss, _ = policy.forward(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step_s.append(time.perf_counter() - t0)
            losses.append(loss.item())
        policy.eval()
        return {"steps": steps, "loss": float(np.mean(losses)),
                "median_step_s": float(np.median(step_s)), "samples": steps * batch_size}
