"""Deterministic fixed-scale observations for SO-101 Pick-and-Place."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

JOINTS_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
_TCP_LOCAL_OFFSET = (0.0071, 0.0, -0.09)


def _robot_joint_ids(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> list[int]:
    if not hasattr(env, "_so101_joint_ids"):
        robot = env.scene[asset_cfg.name]
        env._so101_joint_ids, _ = robot.find_joints(JOINTS_ORDER, preserve_order=True)
    return env._so101_joint_ids


def _tcp_pose_w(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> tuple[torch.Tensor, torch.Tensor]:
    robot = env.scene[robot_cfg.name]
    if not hasattr(env, "_so101_gripper_body_id"):
        ids, _ = robot.find_bodies(["gripper"])
        env._so101_gripper_body_id = ids[0]
        env._so101_tcp_offset = torch.tensor(_TCP_LOCAL_OFFSET, device=env.device, dtype=torch.float32).repeat(
            env.num_envs, 1
        )
    bid = env._so101_gripper_body_id
    g_pos = robot.data.body_pos_w[:, bid]
    g_quat = robot.data.body_quat_w[:, bid]
    tcp_pos = g_pos + quat_apply(g_quat, env._so101_tcp_offset)
    return tcp_pos, g_quat


def _entity_pos_w(env: ManagerBasedRLEnv, entity_cfg: SceneEntityCfg, use_tcp: bool = False) -> torch.Tensor:
    if use_tcp:
        pos_w, _ = _tcp_pose_w(env)
        return pos_w
    asset = env.scene[entity_cfg.name]
    return asset.data.root_pos_w


def _entity_quat_w(env: ManagerBasedRLEnv, entity_cfg: SceneEntityCfg, use_tcp: bool = False) -> torch.Tensor:
    if use_tcp:
        _, quat_w = _tcp_pose_w(env)
        return quat_w
    asset = env.scene[entity_cfg.name]
    return asset.data.root_quat_w


def joint_pos_norm(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    ids = _robot_joint_ids(env, asset_cfg)
    q = robot.data.joint_pos[:, ids]
    lim = robot.data.soft_joint_pos_limits[:, ids]
    lo, hi = lim[..., 0], lim[..., 1]
    return 2.0 * (q - lo) / (hi - lo) - 1.0


def joint_vel_scaled(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), scale: float = 0.1
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    ids = _robot_joint_ids(env, asset_cfg)
    return robot.data.joint_vel[:, ids] * scale


def pos_in_base(
    env: ManagerBasedRLEnv,
    entity_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    use_tcp: bool = False,
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    base_pos = robot.data.root_pos_w
    base_quat = robot.data.root_quat_w
    pos_w = _entity_pos_w(env, entity_cfg, use_tcp=use_tcp)
    return quat_apply(quat_conjugate(base_quat), pos_w - base_pos)


def quat_in_base(
    env: ManagerBasedRLEnv,
    entity_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    use_tcp: bool = False,
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    base_quat = robot.data.root_quat_w
    quat_w = _entity_quat_w(env, entity_cfg, use_tcp=use_tcp)
    return quat_mul(quat_conjugate(base_quat), quat_w)


def rel_pos_scaled(
    env: ManagerBasedRLEnv,
    a_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    b_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    scale: float = 1.0 / 0.3,
    a_is_tcp: bool = False,
) -> torch.Tensor:
    """Vector (b - a) in robot base frame, scaled by 1/0.3 m."""
    a = pos_in_base(env, a_cfg, use_tcp=a_is_tcp)
    b = pos_in_base(env, b_cfg, use_tcp=False)
    return ((b - a) * scale).clamp(-3.0, 3.0)


def object_lin_vel_b(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    return quat_apply(quat_conjugate(robot.data.root_quat_w), obj.data.root_lin_vel_w)


def finger_contact_forces_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    g_sensor = env.scene["gripper_contact"]
    j_sensor = env.scene["jaw_contact"]
    f_g = torch.norm(g_sensor.data.force_matrix_w[:, 0, 0, :], dim=-1, keepdim=True)
    f_j = torch.norm(j_sensor.data.force_matrix_w[:, 0, 0, :], dim=-1, keepdim=True)
    return torch.cat([f_g, f_j], dim=-1).clamp(0.0, 20.0) * 0.1
