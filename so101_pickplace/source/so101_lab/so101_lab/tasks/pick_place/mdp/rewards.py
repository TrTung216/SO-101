"""Staged reward terms for SO-101 Pick-and-Place."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from .observations import _robot_joint_ids, _tcp_pose_w


def _tcp_obj_dist(env: ManagerBasedRLEnv) -> torch.Tensor:
    tcp_pos, _ = _tcp_pose_w(env)
    obj_pos = env.scene["object"].data.root_pos_w
    return torch.norm(tcp_pos - obj_pos, dim=-1)


def is_grasped(
    env: ManagerBasedRLEnv, 
    dist_th: float = 0.032, 
    grip_closed_th: float = 0.45, 
    force_th: float = 0.05
) -> torch.Tensor:
    
    """Grasp = TCP close to object + gripper closed + both finger pads contacting object."""
    near = _tcp_obj_dist(env) < dist_th
    ids = _robot_joint_ids(env, SceneEntityCfg("robot"))
    q_grip = env.scene["robot"].data.joint_pos[:, ids[5]]
    closed = q_grip < grip_closed_th

    f_g = torch.norm(env.scene["gripper_contact"].data.force_matrix_w[:, 0, 0, :], dim=-1)
    f_j = torch.norm(env.scene["jaw_contact"].data.force_matrix_w[:, 0, 0, :], dim=-1)
    touching = (f_g > force_th) & (f_j > force_th)
    return near & closed & touching


def _placed_gently(
    env: ManagerBasedRLEnv, xy_tol: float = 0.042, z_tol: float = 0.012, tray_floor_z: float = 0.006
) -> torch.Tensor:
    """Latch True per-episode only once cube is lowered within z_tol of tray floor WHILE still grasped."""
    if not hasattr(env, "_so101_placed_gently"):
        env._so101_placed_gently = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._so101_placed_gently &= env.episode_length_buf > 1
    obj_z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    touching_floor_grasped = (
        is_grasped(env)
        & (_obj_tray_xy_dist(env) < xy_tol)
        & (obj_z > tray_floor_z)
        & (obj_z < (tray_floor_z + 0.015 + z_tol))
    )
    env._so101_placed_gently |= touching_floor_grasped
    return env._so101_placed_gently


def _valid_in_tray(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cube is in tray AND either still being lowered gently (grasped) or already placed gently."""
    return in_tray(env) & (is_grasped(env) | _placed_gently(env))


def reaching_reward(env: ManagerBasedRLEnv, std: float = 0.10) -> torch.Tensor:
    d = _tcp_obj_dist(env)
    return torch.where(_valid_in_tray(env), torch.ones_like(d), 1.0 - torch.tanh(d / std))


def _obj_tray_xy_dist(env: ManagerBasedRLEnv) -> torch.Tensor:
    obj_pos = env.scene["object"].data.root_pos_w
    tray_pos = env.scene["tray_base"].data.root_pos_w
    return torch.norm(obj_pos[:, :2] - tray_pos[:, :2], dim=-1)


def grasp_closure_reward(
    env: ManagerBasedRLEnv, dist_th: float = 0.04, grip_closed_th: float = 0.45
) -> torch.Tensor:
    """Smoothly reward closing gripper near cube; keep full milestone credit once cube is validly in tray."""
    inside = _valid_in_tray(env)
    near = (_tcp_obj_dist(env) < dist_th) & (~inside)
    ids = _robot_joint_ids(env, SceneEntityCfg("robot"))
    q_grip = env.scene["robot"].data.joint_pos[:, ids[5]]
    closure = ((grip_closed_th - q_grip) / grip_closed_th).clamp(0.0, 1.0)
    return torch.where(inside, torch.ones_like(closure), near.float() * closure)


def grasp_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Bilateral grasp reward; preserved after gentle placement so releasing never loses credit."""
    return (is_grasped(env) | _valid_in_tray(env)).float()


def lift_reward(env: ManagerBasedRLEnv, minimal_height: float = 0.025, table_z: float = 0.0) -> torch.Tensor:
    """Binary milestone for lifting cube off desk; preserved while lowering gently & after gentle placement."""
    obj_z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    lifted = (obj_z - table_z - 0.015) > minimal_height
    return ((is_grasped(env) & lifted) | _valid_in_tray(env)).float()


def place_progress(
    env: ManagerBasedRLEnv, std: float = 0.30, minimal_height: float = 0.025, table_z: float = 0.0
) -> torch.Tensor:
    """Held-object 3D goal tracking with smooth arch over tray wall down to tray floor."""
    obj_local = env.scene["object"].data.root_pos_w - env.scene.env_origins
    tray_local = env.scene["tray_base"].data.root_pos_w - env.scene.env_origins
    d_xy = torch.norm(obj_local[:, :2] - tray_local[:, :2], dim=-1)
    alpha = ((d_xy - 0.030) / 0.020).clamp(0.0, 1.0)
    goal = tray_local.clone()
    goal[:, 2] = 0.021 + alpha * (0.048 - 0.021)
    d_3d = torch.norm(obj_local - goal, dim=-1)
    lifted = (obj_local[:, 2] - table_z - 0.015) > minimal_height
    held_off_desk = is_grasped(env) & lifted
    return (held_off_desk | _valid_in_tray(env)).float() * (1.0 - torch.tanh(d_3d / std))


def lower_to_tray_reward(
    env: ManagerBasedRLEnv, xy_th: float = 0.040, tray_floor_z: float = 0.006, std: float = 0.03
) -> torch.Tensor:
    """Extra reward for lowering cube onto tray floor (only while grasped or already placed gently)."""
    inside_xy = _obj_tray_xy_dist(env) < xy_th
    obj_z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    above_floor = obj_z > tray_floor_z
    valid = is_grasped(env) | _placed_gently(env)
    target_z = tray_floor_z + 0.015
    dz = torch.abs(obj_z - target_z)
    return (inside_xy & above_floor & valid).float() * (1.0 - torch.tanh(dz / std))


def _settled_in_tray(env: ManagerBasedRLEnv, low_z_tol: float = 0.012, tray_floor_z: float = 0.006) -> torch.Tensor:
    obj_z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return in_tray(env) & _placed_gently(env, z_tol=low_z_tol, tray_floor_z=tray_floor_z) & (
        obj_z < (tray_floor_z + 0.015 + low_z_tol)
    )


def release_in_tray_reward(
    env: ManagerBasedRLEnv, low_z_tol: float = 0.012, tray_floor_z: float = 0.006
) -> torch.Tensor:
    """Stage B1: immediately reward opening gripper jaws ONLY after cube touched tray floor while grasped."""
    settled = _settled_in_tray(env, low_z_tol=low_z_tol, tray_floor_z=tray_floor_z)
    ids = _robot_joint_ids(env, SceneEntityCfg("robot"))
    q_grip = env.scene["robot"].data.joint_pos[:, ids[5]]
    open_prog = ((q_grip - 0.25) / 0.40).clamp(0.0, 1.0)
    act_open = ((env.action_manager.action[:, 5] + 1.0) / 2.0).clamp(0.0, 1.0)
    return settled.float() * (0.5 * open_prog + 0.5 * act_open)


def retreat_in_tray_reward(
    env: ManagerBasedRLEnv, low_z_tol: float = 0.012, tray_floor_z: float = 0.006, grip_open_th: float = 0.45
) -> torch.Tensor:
    """Stage B2: strongly reward lifting TCP straight up & away (>4 cm) after gentle placement + jaw opening."""
    settled = _settled_in_tray(env, low_z_tol=low_z_tol, tray_floor_z=tray_floor_z)
    ids = _robot_joint_ids(env, SceneEntityCfg("robot"))
    q_grip = env.scene["robot"].data.joint_pos[:, ids[5]]
    opened = (~is_grasped(env)) & (q_grip > grip_open_th)
    tcp_pos, _ = _tcp_pose_w(env)
    obj_pos = env.scene["object"].data.root_pos_w
    retreat_dist = (_tcp_obj_dist(env) / 0.05).clamp(0.0, 1.0)
    retreat_up = ((tcp_pos[:, 2] - obj_pos[:, 2]) / 0.06).clamp(0.0, 1.0)
    return (settled & opened).float() * (0.5 * retreat_dist + 0.5 * retreat_up)


def hold_in_tray_penalty(
    env: ManagerBasedRLEnv, low_z_tol: float = 0.012, tray_floor_z: float = 0.006
) -> torch.Tensor:
    """Discourage keeping jaws clamped on the cube once it has touched the tray floor."""
    settled = _settled_in_tray(env, low_z_tol=low_z_tol, tray_floor_z=tray_floor_z)
    return (settled & is_grasped(env)).float()


def in_tray(env: ManagerBasedRLEnv, xy_tol: float = 0.04, z_tol: float = 0.03, tray_floor_z: float = 0.006) -> torch.Tensor:
    obj_pos = env.scene["object"].data.root_pos_w
    tray_pos = env.scene["tray_base"].data.root_pos_w
    d_xy = torch.norm(obj_pos[:, :2] - tray_pos[:, :2], dim=-1)
    obj_z = obj_pos[:, 2] - env.scene.env_origins[:, 2]
    in_z = (obj_z > tray_floor_z) & (obj_z < (tray_floor_z + 0.015 + z_tol))
    return (d_xy < xy_tol) & in_z


def success_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    released = _tcp_obj_dist(env) > 0.04
    slow = torch.norm(env.scene["object"].data.root_lin_vel_w, dim=-1) < 0.05
    return (in_tray(env) & _placed_gently(env) & released & slow).float()


def table_collision_penalty(env: ManagerBasedRLEnv, force_th: float = 5.0) -> torch.Tensor:
    sensor = env.scene["arm_contact"]
    if not hasattr(env, "_so101_non_gripper_body_ids"):
        env._so101_non_gripper_body_ids = [
            i for i, n in enumerate(sensor.body_names) if n not in ("base", "base_link", "gripper", "jaw")
        ]
    idx = env._so101_non_gripper_body_ids
    if not idx:
        return torch.zeros(env.num_envs, device=env.device)
    forces = torch.norm(sensor.data.net_forces_w[:, idx, :], dim=-1)
    return (forces.max(dim=-1).values > force_th).float()


def joint_limit_violation(env: ManagerBasedRLEnv, margin: float = 0.05) -> torch.Tensor:
    robot = env.scene["robot"]
    ids = _robot_joint_ids(env, SceneEntityCfg("robot"))
    q = robot.data.joint_pos[:, ids]
    lim = robot.data.soft_joint_pos_limits[:, ids]
    lo, hi = lim[..., 0], lim[..., 1]
    return ((q < lo + margin) | (q > hi - margin)).float().sum(dim=-1)


def object_dropped_penalty(env: ManagerBasedRLEnv, min_z: float = -0.02, max_dist: float = 0.45) -> torch.Tensor:
    obj_local = env.scene["object"].data.root_pos_w - env.scene.env_origins
    out = (obj_local[:, 2] < min_z) | (torch.norm(obj_local[:, :2], dim=-1) > max_dist)
    return out.float()
