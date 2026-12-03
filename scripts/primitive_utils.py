"""Pure-Python helpers for Option 2 High-level Pick-and-Place Primitives (no Isaac Sim dependency)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PrimitiveBounds:
    pick_x_range: tuple[float, float] = (0.12, 0.22)
    pick_y_range: tuple[float, float] = (-0.18, -0.08)
    pick_yaw_range: tuple[float, float] = (-0.8, 0.8)
    place_x_range: tuple[float, float] = (0.240, 0.290)
    place_y_range: tuple[float, float] = (0.032, 0.072)
    place_yaw_range: tuple[float, float] = (-0.5, 0.5)


def map_primitive_action(
    action: np.ndarray, bounds: PrimitiveBounds
) -> tuple[float, float, float, float, float, float]:
    """Map normalized action in [-1, 1]^6 to (x_pick, y_pick, theta_pick, x_place, y_place, theta_place)."""
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)

    def lerp(v: float, lo_hi: tuple[float, float]) -> float:
        return 0.5 * (lo_hi[0] + lo_hi[1]) + 0.5 * (lo_hi[1] - lo_hi[0]) * v

    return (
        lerp(a[0], bounds.pick_x_range),
        lerp(a[1], bounds.pick_y_range),
        lerp(a[2], bounds.pick_yaw_range),
        lerp(a[3], bounds.place_x_range),
        lerp(a[4], bounds.place_y_range),
        lerp(a[5], bounds.place_yaw_range),
    )


def compute_primitive_reward(
    ik_valid: bool,
    fell_off_table: bool,
    settled_in_tray: bool,
    lifted: bool,
    pick_err_xy: float,
    d_goal_before: float,
    d_goal_after: float,
    cube_z_after_lift: float,
    cube_z_after: float,
    initial_cube_z: float,
    q_grip_after: float,
    lift_cap_z: float = 0.110,
) -> float:
    """Compute shaped Option 2 macro-step reward with differential distance and capped lift height."""
    step_penalty = 0.0 if settled_in_tray else 0.5
    if not ik_valid:
        return -2.0 - step_penalty

    # 1. R_reach: smooth bounded pick-point accuracy (avoids pure -d early termination trap)
    r_reach = 2.5 * float(np.exp(-((pick_err_xy / 0.025) ** 2)))

    # 2. R_grasp: computed from sim cube_z (training only, never exposed in obs), capped at z=0.11 m
    capped_lift = max(0.0, min(cube_z_after_lift, lift_cap_z) - initial_cube_z)
    norm_cap = max(1e-6, lift_cap_z - initial_cube_z)
    r_grasp = 2.0 * (capped_lift / norm_cap) + (2.0 if lifted else 0.0)

    # 3. R_move: differential progress toward tray center (Delta d = d_{t-1} - d_t)
    r_move = 4.0 * float(np.clip(d_goal_before - d_goal_after, -0.15, 0.35))

    # 4. R_place: big bonus only when inside tray, settled, and gripper open
    r_place = 0.0
    if settled_in_tray:
        r_place += 10.0
    elif lifted and q_grip_after > 0.25 and cube_z_after < 0.095:
        r_place += 2.0 * float(np.exp(-((d_goal_after / 0.035) ** 2)))

    # 5. R_penalty
    r_pen = step_penalty
    if fell_off_table:
        r_pen += 3.0
    elif lifted and cube_z_after < 0.085 and d_goal_after > 0.08:
        r_pen += 0.5

    return float(r_reach + r_grasp + r_move + r_place - r_pen)


# One initial attempt plus two retries.
MAX_MACRO_STEPS = 3
