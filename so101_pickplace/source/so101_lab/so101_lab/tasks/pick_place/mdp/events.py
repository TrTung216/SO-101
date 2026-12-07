"""Domain randomization and reset events for SO-101 Pick-and-Place."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_from_euler_xyz, sample_uniform


def randomize_action_delay(env: ManagerBasedRLEnv, env_ids: torch.Tensor, term_name: str = "arm_action", max_delay: int = 1):
    term = env.action_manager.get_term(term_name)
    term._delay[env_ids] = torch.randint(0, max_delay + 1, (len(env_ids),), device=env.device)


def reset_object_and_tray(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    obj_x_range: tuple[float, float] = (0.12, 0.21),
    obj_y_range: tuple[float, float] = (0.01, 0.09),
    tray_x_range: tuple[float, float] = (0.06, 0.16),
    tray_y_range: tuple[float, float] = (0.175, 0.235),
    tray_yaw_range: tuple[float, float] = (-0.26, 0.26),
):
    """Reset cube and 5-part tray in non-overlapping reachable regions."""
    n = len(env_ids)
    dev = env.device
    origins = env.scene.env_origins[env_ids]

    # Cube spawn
    ox = sample_uniform(obj_x_range[0], obj_x_range[1], (n,), dev)
    oy = sample_uniform(obj_y_range[0], obj_y_range[1], (n,), dev)
    oz = torch.full((n,), 0.0155, device=dev)
    obj_yaw = sample_uniform(-3.14159, 3.14159, (n,), dev)
    zeros = torch.zeros_like(obj_yaw)
    obj_quat = quat_from_euler_xyz(zeros, zeros, obj_yaw)
    obj_pos = origins + torch.stack([ox, oy, oz], dim=-1)
    obj = env.scene["object"]
    obj.write_root_pose_to_sim(torch.cat([obj_pos, obj_quat], dim=-1), env_ids=env_ids)
    obj.write_root_velocity_to_sim(torch.zeros((n, 6), device=dev), env_ids=env_ids)

    # Tray spawn (tray_base RigidObject kinematic + 4 walls offset or single rigid tray_base)
    tx = sample_uniform(tray_x_range[0], tray_x_range[1], (n,), dev)
    ty = sample_uniform(tray_y_range[0], tray_y_range[1], (n,), dev)
    tz = torch.full((n,), 0.003, device=dev)
    tyaw = sample_uniform(tray_yaw_range[0], tray_yaw_range[1], (n,), dev)
    tquat = quat_from_euler_xyz(zeros, zeros, tyaw)
    tpos = origins + torch.stack([tx, ty, tz], dim=-1)
    tray_base = env.scene["tray_base"]
    tray_base.write_root_pose_to_sim(torch.cat([tpos, tquat], dim=-1), env_ids=env_ids)

    # Sync the 4 tray walls relative to tray_base
    cos_y, sin_y = torch.cos(tyaw), torch.sin(tyaw)
    wall_offsets = {
        "tray_front": (0.0, -0.050, 0.0125),
        "tray_back": (0.0, 0.050, 0.0125),
        "tray_left": (-0.050, 0.0, 0.0125),
        "tray_right": (0.050, 0.0, 0.0125),
    }
    for name, (lx, ly, lz) in wall_offsets.items():
        wx = tx + cos_y * lx - sin_y * ly
        wy = ty + sin_y * lx + cos_y * ly
        wz = torch.full((n,), lz, device=dev)
        wpos = origins + torch.stack([wx, wy, wz], dim=-1)
        env.scene[name].write_root_pose_to_sim(torch.cat([wpos, tquat], dim=-1), env_ids=env_ids)
