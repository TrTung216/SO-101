"""Safety guardrails for physical SO-101 deployment."""

from __future__ import annotations

import numpy as np

TABLE_Z_MARGIN = 0.01  # m, TCP must stay above table + margin
MAX_TRACK_ERR = 0.25   # rad, target cannot lead measured angle beyond this


def limit_target(target: np.ndarray, q_meas: np.ndarray, tcp_pos_b: np.ndarray, table_z: float = 0.0) -> np.ndarray:
    """Clamp target tracking error and block downward table collisions."""
    target = np.clip(target, q_meas - MAX_TRACK_ERR, q_meas + MAX_TRACK_ERR)
    if tcp_pos_b[2] < table_z + TABLE_Z_MARGIN:
        return q_meas.copy()
    return target


def watchdog_ok(loop_time: float, dt: float) -> bool:
    """Ensure loop jitter remains within 2x control period."""
    return loop_time < 2.0 * dt
