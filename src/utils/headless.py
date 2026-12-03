"""Make MuJoCo importable on a machine with no display.

macOS needs nothing. A Linux server without a GPU has no EGL driver, so
MuJoCo must use OSMesa software rendering (``apt install libosmesa6``).
Must run before ``import robosuite``.
"""

import os
import sys


def configure() -> None:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")


configure()
