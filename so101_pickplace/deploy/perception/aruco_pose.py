"""Perception interface template for ArUco / camera -> base-frame object & tray poses."""

from __future__ import annotations

import numpy as np


def get_object_and_tray_in_base() -> tuple[np.ndarray, np.ndarray]:
    """Return (obj_pos_b, tray_pos_b) in meters in the robot base frame.

    Replace this stub with calibrated camera + ArUco pose estimation.
    """
    raise NotImplementedError("Integrate camera/ArUco hand-eye pose estimation before real deployment.")
