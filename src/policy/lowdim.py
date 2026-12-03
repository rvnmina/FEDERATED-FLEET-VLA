"""Low-dimensional observation vector for the small, CPU-trainable policy.

Why a second policy at all? Fine-tuning the 450M-parameter SmolVLA across a
16-robot fleet for hundreds of runs does not fit on a laptop CPU. The federated
questions this project asks - how does each network constraint degrade
learning - are about the *optimisation*, so they are answered with a small
policy that trains in seconds, and SmolVLA is kept for the payload and latency
measurements that depend on its real size (see ``smolvla_client.py``).

Design rules, each one a decision a reviewer may ask about:

* **Embodiment-agnostic.** Positions are in the world frame, never joint
  angles, so a Panda and a UR5e produce comparable vectors.
* **Gripper padded to a fixed width.** A Panda gripper reports 2 joint
  positions, a Robotiq 140 reports 6. We zero-pad to ``GRIPPER_DIM`` - the same
  trick SmolVLA uses (it pads states to 32) - so every robot's vector has one
  length and FedAvg can average one network.
* **Quaternion sign fixed.** q and -q are the same rotation. Kinova3 and UR5e
  report the top-down grasp as roughly (-1, 0, 0, 0), Panda as (+1, 0, 0, 0).
  Left alone, the network would see two different inputs for one pose.
* **Fixed normalisation constants.** Per-client mean/std would leak each
  robot's data distribution and give every client a different input scale.
"""

from __future__ import annotations

import numpy as np

GRIPPER_DIM = 6
# Table centre in robosuite's world frame (table_offset of the Lift arena).
TABLE_CENTRE = np.array([0.0, 0.0, 0.8])
POS_SCALE = 0.15          # metres -> roughly unit range over the workspace
GRIPPER_SCALE = 10.0      # finger joints move ~0.04 m or ~0.8 rad
QUAT_REF = np.array([1.0, 0.0, 0.0, 0.0])  # top-down grasp, (x, y, z, w)

# eef_pos 3 + eef_quat 4 + gripper 6 + cube_pos 3 + gripper_to_cube 3
OBS_DIM = 3 + 4 + GRIPPER_DIM + 3 + 3


def canonical_quat(q: np.ndarray) -> np.ndarray:
    """Pick the sign of q that lies in the same hemisphere as ``QUAT_REF``."""
    q = np.asarray(q, dtype=float)
    return -q if float(q @ QUAT_REF) < 0 else q


def pad_gripper(qpos: np.ndarray) -> np.ndarray:
    out = np.zeros(GRIPPER_DIM)
    q = np.asarray(qpos, dtype=float)[:GRIPPER_DIM]
    out[: len(q)] = q
    return out


def lowdim_features(obs: dict) -> np.ndarray:
    """robosuite observation dict -> float32 vector of length ``OBS_DIM``."""
    eef = (np.asarray(obs["robot0_eef_pos"]) - TABLE_CENTRE) / POS_SCALE
    quat = canonical_quat(obs["robot0_eef_quat"])
    grip = np.clip(pad_gripper(obs["robot0_gripper_qpos"]) * GRIPPER_SCALE, -10.0, 10.0)
    cube = (np.asarray(obs["cube_pos"]) - TABLE_CENTRE) / POS_SCALE
    rel = np.asarray(obs["gripper_to_cube_pos"]) / POS_SCALE
    return np.concatenate([eef, quat, grip, cube, rel]).astype(np.float32)
