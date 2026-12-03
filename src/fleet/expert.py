"""Scripted expert for Lift: the demonstrator every robot imitates.

Behaviour cloning needs demonstrations. On a real fleet those come from
teleoperation; here a four-phase state machine produces them:

    0 APPROACH  move 10 cm above the cube, gripper open
    1 DESCEND   lower onto the cube, gripper open
    2 GRASP     hold position, close the gripper for ``grasp_steps`` steps
    3 LIFT      raise the cube to ``lift_z``

The expert reads ``cube_pos`` (privileged ground truth). That is fine for a
demonstrator - a human teleoperator also knows where the cube is - but the
student policy only sees what ``src/policy/lowdim.py`` gives it.

Actions follow robosuite's default OSC_POSE controller in delta mode:
a[0:3] in [-1, 1] maps to +-5 cm of end-effector motion per step, a[3:6]
is rotation (held at 0: the default grasp is already top-down) and a[6] is
the gripper (-1 open, +1 close). Because the command is Cartesian, the same
expert drives every arm in ``heterogeneity.EMBODIMENTS``.
"""

from __future__ import annotations

import numpy as np

APPROACH, DESCEND, GRASP, LIFT = 0, 1, 2, 3


class LiftExpert:
    def __init__(
        self,
        hover: float = 0.10,
        grasp_depth: float = -0.005,
        grasp_steps: int = 15,
        lift_z: float = 1.05,
        gain: float = 1.5,
        max_descend_steps: int = 40,
    ):
        self.hover = hover
        self.grasp_depth = grasp_depth
        self.grasp_steps = grasp_steps
        self.lift_z = lift_z
        self.gain = gain
        self.max_descend_steps = max_descend_steps
        self.reset()

    def reset(self) -> None:
        self.phase = APPROACH
        self._t = 0  # steps spent in the current phase

    def _go(self, phase: int) -> None:
        self.phase, self._t = phase, 0

    def act(self, obs: dict) -> np.ndarray:
        eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
        cube = np.asarray(obs["cube_pos"], dtype=float)
        self._t += 1

        if self.phase == APPROACH:
            target, grip = cube + [0.0, 0.0, self.hover], -1.0
            err = target - eef
            if np.linalg.norm(err[:2]) < 0.012 and abs(err[2]) < 0.02:
                self._go(DESCEND)
        elif self.phase == DESCEND:
            target, grip = cube + [0.0, 0.0, self.grasp_depth], -1.0
            # The time-out stops an arm that cannot reach the exact depth
            # (a different gripper sits a few mm higher) from hovering forever.
            if np.linalg.norm(target - eef) < 0.012 or self._t > self.max_descend_steps:
                self._go(GRASP)
        elif self.phase == GRASP:
            target, grip = eef.copy(), 1.0
            target[:2] = cube[:2]  # keep centred while the fingers close
            if self._t >= self.grasp_steps:
                self._go(LIFT)
        else:  # LIFT
            target, grip = eef.copy(), 1.0
            target[2] = self.lift_z

        action = np.zeros(7)
        # Proportional control: 5 cm of error = one full unit of command.
        action[:3] = np.clip((target - eef) / 0.05 * self.gain, -1.0, 1.0)
        action[6] = grip
        return action
