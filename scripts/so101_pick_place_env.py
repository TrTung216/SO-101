"""Single-object SO-101 Gym/RL environment (60 Hz physics / 30 Hz policy, decimation=2) for Demo 1."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, sample_uniform

from demo1_contract import joint_indices, load_contract
from ppo_agent import classify_failure_mode
from so101_kinematics import Kinematics

ROOT_DIR = Path(__file__).resolve().parents[1]
SO101_USD_PATH = ROOT_DIR / "assets" / "robots" / "so101_follower.usd"


@configclass
class SO101PickPlaceEnvCfg(DirectRLEnvCfg):
    """Configuration for Demo 1 single-cube pick-and-place RL environment."""

    # Timing: 60 Hz physics / 30 Hz policy (decimation = 2), verified against config/demo1.json in env.__init__
    episode_length_s = 8.0
    decimation = 2
    action_space = 6
    observation_space = 34
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="min",
            static_friction=0.8,
            dynamic_friction=0.6,
            restitution=0.0,
        ),
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=1.2,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/SO101",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SO101_USD_PATH),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=2,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.04),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                effort_limit_sim=10.0,
                velocity_limit_sim=2.0,
                stiffness=80.0,
                damping=4.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["gripper"],
                effort_limit_sim=0.4,
                velocity_limit_sim=1.0,
                stiffness=10.0,
                damping=0.5,
            ),
        },
    )

    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, 0.03, 0.03),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=2,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.025),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.9,
                dynamic_friction=0.7,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.12, 0.10)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.17, -0.13, 0.057), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    # Action / reset parameters
    arm_action_scale: float = 0.055  # rad per 30 Hz step (~1.65 rad/s max, < velocity_limit_sim=2.0)
    gripper_close_rad: float = -0.12
    gripper_open_rad: float = 0.80
    gripper_max_delta: float = 0.22
    ready_ee_pos: tuple[float, float, float] = (0.18, -0.09, 0.135)
    reset_joint_noise: float = 0.06
    cube_init_pos: tuple[float, float, float] = (0.17, -0.13, 0.057)
    cube_xy_jitter: float = 0.015

    # Reachable Demo 1 tray center (matching sorting_scene.py / pick_place.py)
    tray_center: tuple[float, float, float] = (0.27, 0.075, 0.061)
    tray_x_bounds: tuple[float, float] = (0.244, 0.296)
    tray_y_bounds: tuple[float, float] = (0.047, 0.103)
    settle_steps_required: int = 6  # 0.2s stable inside tray with gripper open


class SO101PickPlaceEnv(DirectRLEnv):
    """Vectorized GPU environment for SO-101 single-cube pick-and-place."""

    cfg: SO101PickPlaceEnvCfg

    def __init__(self, cfg: SO101PickPlaceEnvCfg, render_mode: str | None = None, **kwargs):
        self.contract = load_contract()
        expected_dt = 1.0 / float(self.contract["physics_hz"])
        expected_decimation = int(self.contract["physics_hz"] // self.contract["control_hz"])
        if not np.isclose(cfg.sim.dt, expected_dt):
            raise ValueError(f"sim.dt ({cfg.sim.dt}) must match contract physics_hz ({expected_dt})")
        if cfg.decimation != expected_decimation:
            raise ValueError(f"decimation ({cfg.decimation}) must match contract ({expected_decimation})")

        super().__init__(cfg, render_mode, **kwargs)

        # Enforce Demo 1 joint order and root pose contract
        self.joint_idx = joint_indices(self._robot.joint_names, self.contract)
        self.joint_idx_t = torch.tensor(self.joint_idx, device=self.device, dtype=torch.long)
        self.gripper_body_idx = self._robot.find_bodies("gripper")[0][0]
        self.tcp_offset = torch.tensor([0.0071, 0.0, -0.09], device=self.device, dtype=torch.float32).repeat(
            self.num_envs, 1
        )
        self.local_up_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).repeat(
            self.num_envs, 1
        )

        # Joint limits in Demo 1 joint_order
        limits = self._robot.data.soft_joint_pos_limits[0, self.joint_idx_t]
        self.dof_lower = limits[:, 0].to(self.device)
        self.dof_upper = limits[:, 1].to(self.device)

        # Compute neutral ready pose above workspace via IK
        q_ready_arm = Kinematics().solve(list(self.cfg.ready_ee_pos))
        q_ready = np.r_[q_ready_arm, self.cfg.gripper_open_rad].astype(np.float32)
        self.ready_joint_pos = torch.tensor(q_ready, device=self.device, dtype=torch.float32)

        # Buffers in Demo 1 joint_order
        self.joint_targets = self.ready_joint_pos.unsqueeze(0).repeat(self.num_envs, 1)
        self.actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)

        self.cube_init_pos = torch.tensor(self.cfg.cube_init_pos, device=self.device, dtype=torch.float32)
        self.tray_goal_pos = torch.tensor(self.cfg.tray_center, device=self.device, dtype=torch.float32)
        self.tray_hover_pos = torch.tensor(
            [self.cfg.tray_center[0], self.cfg.tray_center[1], self.cfg.tray_center[2] + 0.025],
            device=self.device,
            dtype=torch.float32,
        )

        # Episode tracking buffers for metrics and termination
        self.ep_return = torch.zeros(self.num_envs, device=self.device)
        self.max_cube_z = torch.full((self.num_envs,), self.cfg.cube_init_pos[2], device=self.device)
        self.settle_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.completed_episodes: list[dict] = []

        # Cached kinematics values
        self.tcp_pos_env = torch.zeros((self.num_envs, 3), device=self.device)
        self.gripper_up_z = torch.ones(self.num_envs, device=self.device)
        self.cube_pos_env = torch.zeros((self.num_envs, 3), device=self.device)
        self.cube_vel_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._compute_intermediate_values()

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self._cube = RigidObject(self.cfg.cube)
        self.scene.articulations["robot"] = self._robot
        self.scene.rigid_objects["cube"] = self._cube

        # Spawn static Table, WhiteMat, and reachable Zone_A_Cubes tray inside env_0 before cloning
        mat = sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6, restitution=0.0)

        def spawn_static_box(rel_path: str, size: tuple[float, float, float], pos: tuple[float, float, float], color):
            box_cfg = sim_utils.CuboidCfg(
                size=size,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                physics_material=mat,
            )
            box_cfg.func(f"/World/envs/env_0/{rel_path}", box_cfg, translation=pos)

        spawn_static_box("Table", (0.70, 0.65, 0.04), (0.18, 0.0, 0.02), (0.46, 0.28, 0.13))
        spawn_static_box("WhiteMat", (0.297, 0.210, 0.002), (0.25, -0.095, 0.041), (0.94, 0.94, 0.94))

        cx, cy = self.cfg.tray_center[0], self.cfg.tray_center[1]
        tray_color = (0.85, 0.20, 0.20)
        spawn_static_box("Tray/Base", (0.09, 0.10, 0.006), (cx, cy, 0.043), tray_color)
        for name, size, pos in [
            ("Front", (0.09, 0.004, 0.025), (cx, cy - 0.048, 0.0585)),
            ("Back", (0.09, 0.004, 0.025), (cx, cy + 0.048, 0.0585)),
            ("Left", (0.004, 0.092, 0.025), (cx - 0.043, cy, 0.0585)),
            ("Right", (0.004, 0.092, 0.025), (cx + 0.043, cy, 0.0585)),
        ]:
            spawn_static_box(f"Tray/{name}", size, pos, tray_color)

        ground_cfg = sim_utils.CuboidCfg(
            size=(50.0, 50.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.15, 0.15)),
            physics_material=mat,
        )
        ground_cfg.func("/World/GroundPlane", ground_cfg, translation=(0.0, 0.0, -0.05))

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/GroundPlane"])

        light_cfg = sim_utils.DomeLightCfg(intensity=1500.0, color=(0.8, 0.8, 0.8))
        light_cfg.func("/World/Light", light_cfg)

    def _compute_intermediate_values(self):
        gripper_pos_w = self._robot.data.body_pos_w[:, self.gripper_body_idx]
        gripper_quat_w = self._robot.data.body_quat_w[:, self.gripper_body_idx]
        tcp_pos_w = gripper_pos_w + quat_apply(gripper_quat_w, self.tcp_offset)
        self.tcp_pos_env = tcp_pos_w - self.scene.env_origins

        gripper_up_w = quat_apply(gripper_quat_w, self.local_up_axis)
        self.gripper_up_z = gripper_up_w[:, 2]

        self.cube_pos_env = self._cube.data.root_pos_w - self.scene.env_origins
        self.cube_vel_w = self._cube.data.root_lin_vel_w
        self.max_cube_z = torch.maximum(self.max_cube_z, self.cube_pos_env[:, 2])

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions.copy_(self.actions)
        self.actions = actions.clone().clamp(-1.0, 1.0)

        # Arm: smoothed incremental joint position targets at 30 Hz
        arm_targets = self.joint_targets[:, :5] + self.cfg.arm_action_scale * self.actions[:, :5]

        # Gripper: direct mapped target in [close, open] with per-step delta cap
        grip_mid = 0.5 * (self.cfg.gripper_open_rad + self.cfg.gripper_close_rad)
        grip_half = 0.5 * (self.cfg.gripper_open_rad - self.cfg.gripper_close_rad)
        desired_grip = grip_mid + grip_half * self.actions[:, 5]
        grip_delta = torch.clamp(
            desired_grip - self.joint_targets[:, 5],
            -self.cfg.gripper_max_delta,
            self.cfg.gripper_max_delta,
        )
        grip_targets = self.joint_targets[:, 5] + grip_delta

        next_targets = torch.cat([arm_targets, grip_targets.unsqueeze(-1)], dim=-1)
        self.joint_targets[:] = torch.clamp(next_targets, self.dof_lower, self.dof_upper)

    def _apply_action(self):
        self._robot.set_joint_position_target(self.joint_targets, joint_ids=self.joint_idx)

    def _tray_and_settle_flags(self):
        x, y, z = self.cube_pos_env[:, 0], self.cube_pos_env[:, 1], self.cube_pos_env[:, 2]
        in_tray_xy = (
            (x >= self.cfg.tray_x_bounds[0])
            & (x <= self.cfg.tray_x_bounds[1])
            & (y >= self.cfg.tray_y_bounds[0])
            & (y <= self.cfg.tray_y_bounds[1])
        )
        cube_speed = torch.linalg.norm(self.cube_vel_w, dim=-1)
        q_grip = self._robot.data.joint_pos[:, self.joint_idx_t[5]]
        settled_now = (
            in_tray_xy
            & (torch.abs(z - self.tray_goal_pos[2]) < 0.008)
            & (cube_speed < 0.03)
            & (q_grip > 0.25)
        )
        return in_tray_xy, cube_speed, q_grip, settled_now

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        in_tray_xy, cube_speed, q_grip, settled_now = self._tray_and_settle_flags()

        self.settle_counter = torch.where(settled_now, self.settle_counter + 1, torch.zeros_like(self.settle_counter))
        success = self.settle_counter >= self.cfg.settle_steps_required
        fell_off_table = self.cube_pos_env[:, 2] < 0.035

        terminated = success | fell_off_table
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        # DirectRLEnv resets done environments before returning observations.
        # Preserve the actual final observation for time-limit bootstrapping.
        self.extras['timeout_observation'] = (
            self._get_observations()['policy'].clone() if torch.any(truncated & ~terminated) else None
        )

        # Record completed episodes for accurate logging before _reset_idx clears buffers
        done_mask = terminated | truncated
        if torch.any(done_mask):
            done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1).tolist()
            dist_tray = torch.linalg.norm(self.cube_pos_env[:, :2] - self.tray_goal_pos[:2], dim=-1)
            for idx in done_ids:
                mode = classify_failure_mode(
                    success=bool(success[idx].item()),
                    fell_off_table=bool(fell_off_table[idx].item()),
                    max_cube_z=float(self.max_cube_z[idx].item()),
                    initial_cube_z=float(self.cfg.cube_init_pos[2]),
                    in_tray_xy=bool(in_tray_xy[idx].item()),
                    cube_z=float(self.cube_pos_env[idx, 2].item()),
                    cube_speed=float(cube_speed[idx].item()),
                    gripper_pos=float(q_grip[idx].item()),
                )
                self.completed_episodes.append(
                    {
                        "success": bool(success[idx].item()),
                        "failure_mode": mode,
                        "ep_length": int(self.episode_length_buf[idx].item()) + 1,
                        "max_cube_z": float(self.max_cube_z[idx].item()),
                        "final_dist_to_tray": float(dist_tray[idx].item()),
                    }
                )
        return terminated, truncated

    def _get_rewards(self) -> torch.Tensor:
        q = self._robot.data.joint_pos[:, self.joint_idx_t]
        qd = self._robot.data.joint_vel[:, self.joint_idx_t]
        q_grip = q[:, 5]

        d_tcp_cube = torch.linalg.norm(self.cube_pos_env - self.tcp_pos_env, dim=-1)
        d_cube_goal = torch.linalg.norm(self.cube_pos_env - self.tray_hover_pos, dim=-1)
        in_tray_xy, cube_speed, _, settled_now = self._tray_and_settle_flags()

        # 1. Reach & top-down alignment (moderate scale so hovering never beats grasping/lifting)
        reach_rew = 0.12 * (1.0 - torch.tanh(8.0 * d_tcp_cube))
        align_rew = 0.02 * torch.clamp(self.gripper_up_z, -1.0, 1.0)

        # 2. Pre-grasp gripper gating: stay open while approaching, close once TCP straddles cube
        cube_lifted = self.cube_pos_env[:, 2] > 0.070
        open_norm = torch.clamp((q_grip - 0.15) / 0.65, 0.0, 1.0)
        close_norm = torch.clamp((0.38 - q_grip) / 0.50, 0.0, 1.0)
        near_cube = d_tcp_cube < 0.028

        pregrasp_rew = torch.where(
            (~cube_lifted) & (~in_tray_xy),
            torch.where(near_cube, 0.25 * close_norm, 0.03 * open_norm),
            torch.zeros_like(reach_rew),
        )

        # 3. Lift reward once gripper straddles cube and closes
        grasped_proxy = (d_tcp_cube < 0.042) & (q_grip < 0.30)
        lift_progress = torch.clamp((self.cube_pos_env[:, 2] - 0.058) / 0.070, 0.0, 1.0)
        lift_rew = torch.where(grasped_proxy & (~in_tray_xy), 1.5 * lift_progress, torch.zeros_like(reach_rew))

        # 4. Carry cube toward tray once lifted slightly off mat
        carry_mask = cube_lifted | (grasped_proxy & (self.cube_pos_env[:, 2] > 0.064))
        carry_rew = torch.where(
            carry_mask,
            2.0 * (1.0 - torch.tanh(6.0 * d_cube_goal)) + 0.3 * (~in_tray_xy).float(),
            torch.zeros_like(reach_rew),
        )

        # 5. Release and settle inside tray
        in_tray_zone = in_tray_xy & (self.cube_pos_env[:, 2] < 0.105)
        settle_rew = torch.where(
            in_tray_zone,
            1.0 * open_norm + 0.6 * torch.exp(-15.0 * cube_speed),
            torch.zeros_like(reach_rew),
        )
        success_step_rew = torch.where(settled_now, torch.full_like(reach_rew, 2.5), torch.zeros_like(reach_rew))
        success_terminal = torch.where(
            self.settle_counter >= self.cfg.settle_steps_required,
            torch.full_like(reach_rew, 15.0),
            torch.zeros_like(reach_rew),
        )

        # 6. Regularization & safety penalties
        action_rate = torch.sum((self.actions - self.prev_actions) ** 2, dim=-1)
        vel_penalty = torch.sum(qd ** 2, dim=-1)
        fell_penalty = torch.where(
            self.cube_pos_env[:, 2] < 0.035,
            torch.full_like(reach_rew, 1.0),
            torch.zeros_like(reach_rew),
        )

        reward = (
            reach_rew
            + align_rew
            + pregrasp_rew
            + lift_rew
            + carry_rew
            + settle_rew
            + success_step_rew
            + success_terminal
            - 0.008 * action_rate
            - 0.001 * vel_penalty
            - fell_penalty
        )
        self.ep_return += reward
        return reward

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        n = len(env_ids)

        # Reset robot to ready pose + small uniform joint noise (in Demo 1 joint_order)
        noise = sample_uniform(-self.cfg.reset_joint_noise, self.cfg.reset_joint_noise, (n, 6), self.device)
        noise[:, 5] = 0.0  # Keep gripper open at reset
        q_init = torch.clamp(self.ready_joint_pos.unsqueeze(0) + noise, self.dof_lower, self.dof_upper)
        qd_init = torch.zeros_like(q_init)

        # Map back to USD joint order for write_joint_state_to_sim
        q_usd = torch.zeros_like(q_init)
        q_usd[:, self.joint_idx_t] = q_init
        self._robot.set_joint_position_target(q_init, joint_ids=self.joint_idx, env_ids=env_ids)
        self._robot.write_joint_state_to_sim(q_usd, qd_init, env_ids=env_ids)
        self.joint_targets[env_ids] = q_init

        # Reset cube with small XY jitter on WhiteMat
        cube_pos = self.cube_init_pos.unsqueeze(0).repeat(n, 1) + self.scene.env_origins[env_ids]
        jitter = sample_uniform(-self.cfg.cube_xy_jitter, self.cfg.cube_xy_jitter, (n, 2), self.device)
        cube_pos[:, :2] += jitter
        cube_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).unsqueeze(0).repeat(n, 1)
        cube_vel = torch.zeros((n, 6), device=self.device)
        self._cube.write_root_pose_to_sim(torch.cat([cube_pos, cube_quat], dim=-1), env_ids=env_ids)
        self._cube.write_root_velocity_to_sim(cube_vel, env_ids=env_ids)

        # Reset buffers
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.ep_return[env_ids] = 0.0
        self.max_cube_z[env_ids] = self.cfg.cube_init_pos[2]
        self.settle_counter[env_ids] = 0

        self._compute_intermediate_values()

    def _get_observations(self) -> dict:
        q = self._robot.data.joint_pos[:, self.joint_idx_t]
        qd = self._robot.data.joint_vel[:, self.joint_idx_t]
        q_scaled = 2.0 * (q - self.dof_lower) / (self.dof_upper - self.dof_lower) - 1.0
        qd_scaled = qd * 0.25

        cube_quat = self._cube.data.root_quat_w
        cube_to_tcp = self.cube_pos_env - self.tcp_pos_env
        goal_to_cube = self.tray_goal_pos.unsqueeze(0) - self.cube_pos_env

        obs = torch.cat(
            [
                q_scaled,
                qd_scaled,
                self.tcp_pos_env,
                self.cube_pos_env,
                cube_quat,
                cube_to_tcp,
                goal_to_cube,
                self.actions,
            ],
            dim=-1,
        )
        return {"policy": obs}
