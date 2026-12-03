"""Option 2: High-level Pick-and-Place Primitives RL environment for SO-101 using Kinematics IK."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, sample_uniform

from demo1_contract import joint_indices, load_contract
from ppo_agent import classify_failure_mode
from primitive_utils import PrimitiveBounds, compute_primitive_reward, map_primitive_action
from so101_kinematics import Kinematics

ROOT_DIR = Path(__file__).resolve().parents[1]
SO101_USD_PATH = ROOT_DIR / "assets" / "robots" / "so101_follower.usd"

# Static scene material (matching sorting_scene.py)
_MAT = sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6, restitution=0.0)


def _static_box_cfg(size: tuple[float, float, float], pos: tuple[float, float, float], color, rel_path: str) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{rel_path}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            physics_material=_MAT,
        ),
    )


@configclass
class SO101PrimitiveSceneCfg(InteractiveSceneCfg):
    """Clonable scene for Option 2 Pick-and-Place Primitives."""

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
        spawn=sim_utils.CuboidCfg(
            size=(50.0, 50.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.15, 0.15)),
            physics_material=_MAT,
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.8, 0.8, 0.8)),
    )

    table = _static_box_cfg((0.70, 0.65, 0.04), (0.18, 0.0, 0.02), (0.46, 0.28, 0.13), "Table")
    white_mat = _static_box_cfg((0.297, 0.210, 0.002), (0.25, -0.095, 0.041), (0.94, 0.94, 0.94), "WhiteMat")

    # Reachable Demo 1 tray centered at (0.27, 0.075)
    tray_base = _static_box_cfg((0.09, 0.10, 0.006), (0.27, 0.075, 0.043), (0.85, 0.20, 0.20), "Tray_Base")
    tray_front = _static_box_cfg((0.09, 0.004, 0.025), (0.27, 0.027, 0.0585), (0.85, 0.20, 0.20), "Tray_Front")
    tray_back = _static_box_cfg((0.09, 0.004, 0.025), (0.27, 0.123, 0.0585), (0.85, 0.20, 0.20), "Tray_Back")
    tray_left = _static_box_cfg((0.004, 0.092, 0.025), (0.227, 0.075, 0.0585), (0.85, 0.20, 0.20), "Tray_Left")
    tray_right = _static_box_cfg((0.004, 0.092, 0.025), (0.313, 0.075, 0.0585), (0.85, 0.20, 0.20), "Tray_Right")

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/SO101",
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
        prim_path="{ENV_REGEX_NS}/Cube",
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


@dataclass
class SO101PrimitiveEnvCfg(PrimitiveBounds):
    """Configuration for Option 2 High-level Pick-and-Place Primitives."""

    num_envs: int = 16
    env_spacing: float = 1.2
    device: str = "cuda:0"
    seed: int = 42
    max_macro_steps: int = 2
    observation_space: int = 23
    action_space: int = 6

    # Heights & gripper angles
    pick_hover_z: float = 0.135
    pick_down_z: float = 0.057
    place_hover_z: float = 0.130
    place_down_z: float = 0.066
    gripper_open_rad: float = 0.80
    gripper_close_rad: float = -0.12

    # Reset & tray target
    ready_ee_pos: tuple[float, float, float] = (0.18, -0.09, 0.135)
    cube_init_pos: tuple[float, float, float] = (0.17, -0.13, 0.057)
    cube_xy_jitter: float = 0.020
    cube_yaw_jitter: float = 0.45
    tray_goal_pos: tuple[float, float, float] = (0.27, 0.058, 0.061)
    tray_x_bounds: tuple[float, float] = (0.244, 0.296)
    tray_y_bounds: tuple[float, float] = (0.047, 0.103)

    # Anti-trap reward cap: height reward capped strictly at z=0.11 m
    lift_height_cap_z: float = 0.110
    lift_detect_delta: float = 0.030


class SO101PrimitiveEnv:
    """Vectorized GPU Isaac Lab environment executing Option 2 Pick-and-Place Primitives via Kinematics."""

    # 9-phase contact-based primitive durations (s) at 60 Hz physics / 30 Hz commands (decimation=2)
    PHASE_SPECS = [
        ("APPROACH", 2.0, 0.035),
        ("DESCEND", 2.0, 0.035),
        ("CLOSE", 1.5, 0.035),
        ("LIFT", 2.0, 0.035),
        ("TRANSFER", 3.0, 0.035),
        ("LOWER", 2.0, 0.035),
        ("RELEASE", 1.5, 0.035),
        ("RETREAT", 1.5, 0.035),
        ("SETTLE", 1.5, 0.035),
    ]

    def __init__(self, cfg: SO101PrimitiveEnvCfg, render: bool = False):
        self.cfg = cfg
        self.render_enabled = render
        self.contract = load_contract()
        self.physics_dt = 1.0 / float(self.contract["physics_hz"])  # 1/60
        self.decimation = int(self.contract["physics_hz"] // self.contract["control_hz"])  # 2

        sim_cfg = SimulationCfg(dt=self.physics_dt, device=cfg.device, render_interval=self.decimation)
        self.sim = SimulationContext(sim_cfg)
        self.sim.set_camera_view([0.78, -0.65, 1.05], [0.20, 0.0, 0.06])

        scene_cfg = SO101PrimitiveSceneCfg(
            num_envs=cfg.num_envs,
            env_spacing=cfg.env_spacing,
            replicate_physics=True,
            clone_in_fabric=True,
        )
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        self.device = self.sim.device
        self.num_envs = cfg.num_envs
        self._robot = self.scene["robot"]
        self._cube = self.scene["cube"]

        self.joint_idx = joint_indices(self._robot.joint_names, self.contract)
        self.joint_idx_t = torch.tensor(self.joint_idx, device=self.device, dtype=torch.long)
        self.gripper_body_idx = self._robot.find_bodies("gripper")[0][0]
        self.tcp_offset = torch.tensor([0.0071, 0.0, -0.09], device=self.device, dtype=torch.float32).repeat(
            self.num_envs, 1
        )

        limits = self._robot.data.soft_joint_pos_limits[0, self.joint_idx_t]
        self.dof_lower = limits[:, 0].to(self.device)
        self.dof_upper = limits[:, 1].to(self.device)

        self.kinematics_pool = [Kinematics() for _ in range(self.num_envs)]
        self.executor = ThreadPoolExecutor(max_workers=min(8, max(1, self.num_envs)))

        q_ready_arm = self.kinematics_pool[0].solve(list(cfg.ready_ee_pos))
        self.ready_joint_pos = torch.tensor(
            np.r_[q_ready_arm, cfg.gripper_open_rad].astype(np.float32), device=self.device
        )
        self.cube_init_pos = torch.tensor(cfg.cube_init_pos, device=self.device, dtype=torch.float32)
        self.tray_goal_pos = torch.tensor(cfg.tray_goal_pos, device=self.device, dtype=torch.float32)

        self.macro_step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.max_cube_z = torch.full((self.num_envs,), cfg.cube_init_pos[2], device=self.device)
        self.completed_episodes: list[dict] = []

        self.reset(seed=cfg.seed)

    def _solve_env_primitive(self, env_i: int, action_np: np.ndarray) -> tuple[bool, np.ndarray | None]:
        xp, yp, tp, xd, yd, td = map_primitive_action(action_np, self.cfg)
        k = self.kinematics_pool[env_i]
        try:
            q_pick_hover = k.solve([xp, yp, self.cfg.pick_hover_z], yaw=tp)
            q_pick_down = k.solve([xp, yp, self.cfg.pick_down_z], seed=q_pick_hover, yaw=tp)
            q_place_hover = k.solve([xd, yd, self.cfg.place_hover_z], seed=q_pick_down, yaw=td)
            q_place_down = k.solve([xd, yd, self.cfg.place_down_z], seed=q_place_hover, yaw=td)
        except ValueError:
            return False, None

        g_open = self.cfg.gripper_open_rad
        g_close = self.cfg.gripper_close_rad
        targets = np.stack(
            [
                np.r_[q_pick_hover, g_open],   # APPROACH
                np.r_[q_pick_down, g_open],    # DESCEND
                np.r_[q_pick_down, g_close],   # CLOSE
                np.r_[q_pick_hover, g_close],  # LIFT
                np.r_[q_place_hover, g_close], # TRANSFER
                np.r_[q_place_down, g_close],  # LOWER
                np.r_[q_place_down, g_open],   # RELEASE
                np.r_[q_place_hover, g_open],  # RETREAT
                np.r_[q_place_hover, g_open],  # SETTLE
            ],
            axis=0,
        ).astype(np.float32)
        return True, targets

    def _get_observations(self) -> dict[str, torch.Tensor]:
        q = self._robot.data.joint_pos[:, self.joint_idx_t]
        qd = self._robot.data.joint_vel[:, self.joint_idx_t]
        q_scaled = 2.0 * (q - self.dof_lower) / (self.dof_upper - self.dof_lower) - 1.0
        qd_scaled = qd * 0.25

        gripper_pos_w = self._robot.data.body_pos_w[:, self.gripper_body_idx]
        gripper_quat_w = self._robot.data.body_quat_w[:, self.gripper_body_idx]
        tcp_pos_env = gripper_pos_w + quat_apply(gripper_quat_w, self.tcp_offset) - self.scene.env_origins

        cube_pos_env = self._cube.data.root_pos_w - self.scene.env_origins
        cq = self._cube.data.root_quat_w  # (w, x, y, z)
        cube_yaw = torch.atan2(
            2.0 * (cq[:, 0] * cq[:, 3] + cq[:, 1] * cq[:, 2]),
            1.0 - 2.0 * (cq[:, 2] ** 2 + cq[:, 3] ** 2),
        )
        cube_yaw_sc = torch.stack([torch.sin(cube_yaw), torch.cos(cube_yaw)], dim=-1)
        tray_goal = self.tray_goal_pos.unsqueeze(0).repeat(self.num_envs, 1)

        # Hardware-faithful state (no oracle is_grasped flag!)
        obs = torch.cat(
            [q_scaled, qd_scaled, tcp_pos_env, cube_pos_env, cube_yaw_sc, tray_goal],
            dim=-1,
        )
        return {"policy": obs}

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        q_init = self.ready_joint_pos.unsqueeze(0).repeat(n, 1)
        qd_init = torch.zeros_like(q_init)
        q_usd = torch.zeros_like(q_init)
        q_usd[:, self.joint_idx_t] = q_init
        self._robot.set_joint_position_target(q_init, joint_ids=self.joint_idx, env_ids=env_ids)
        self._robot.write_joint_state_to_sim(q_usd, qd_init, env_ids=env_ids)

        cube_pos = self.cube_init_pos.unsqueeze(0).repeat(n, 1) + self.scene.env_origins[env_ids]
        cube_pos[:, :2] += sample_uniform(-self.cfg.cube_xy_jitter, self.cfg.cube_xy_jitter, (n, 2), self.device)
        yaw = sample_uniform(-self.cfg.cube_yaw_jitter, self.cfg.cube_yaw_jitter, (n,), self.device)
        half_yaw = 0.5 * yaw
        cube_quat = torch.stack(
            [torch.cos(half_yaw), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(half_yaw)], dim=-1
        )
        cube_vel = torch.zeros((n, 6), device=self.device)
        self._cube.write_root_pose_to_sim(torch.cat([cube_pos, cube_quat], dim=-1), env_ids=env_ids)
        self._cube.write_root_velocity_to_sim(cube_vel, env_ids=env_ids)

        self.macro_step_count[env_ids] = 0
        self.max_cube_z[env_ids] = self.cfg.cube_init_pos[2]

    def reset(self, seed: int | None = None):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_idx(all_ids)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.physics_dt)
        return self._get_observations(), {}

    def step(self, actions: torch.Tensor):
        actions_np = actions.detach().cpu().numpy()
        cube_pos_before = (self._cube.data.root_pos_w - self.scene.env_origins).cpu().numpy()

        # Solve IK trajectories in parallel using Kinematics
        futures = [self.executor.submit(self._solve_env_primitive, i, actions_np[i]) for i in range(self.num_envs)]
        ik_results = [f.result() for f in futures]
        ik_valid = np.array([r[0] for r in ik_results], dtype=bool)

        q_start = self._robot.data.joint_pos[:, self.joint_idx_t].clone()
        phase_targets = torch.zeros((self.num_envs, len(self.PHASE_SPECS), 6), device=self.device, dtype=torch.float32)
        for i, (ok, tgt) in enumerate(ik_results):
            if ok and tgt is not None:
                phase_targets[i] = torch.tensor(tgt, device=self.device)
            else:
                phase_targets[i] = q_start[i].unsqueeze(0).repeat(len(self.PHASE_SPECS), 1)

        # Execute 9 phases physically at 60 Hz physics / 30 Hz commands (decimation=2)
        last_cmd = q_start.clone()
        phase_start = q_start.clone()
        cube_z_after_lift = cube_pos_before[:, 2].copy()

        for p_idx, (p_name, duration_s, max_delta) in enumerate(self.PHASE_SPECS):
            n_phys_steps = max(2, round(duration_s / self.physics_dt))
            if n_phys_steps % self.decimation != 0:
                n_phys_steps += 1
            target_p = phase_targets[:, p_idx, :]

            for s in range(n_phys_steps):
                if s % self.decimation == 0:
                    u = min(1.0, (s + 1) / (0.8 * n_phys_steps))
                    u = u * u * (3.0 - 2.0 * u)
                    cmd = phase_start + (target_p - phase_start) * u
                    cmd = torch.clamp(cmd, last_cmd - max_delta, last_cmd + max_delta)
                    last_cmd = cmd
                    self._robot.set_joint_position_target(cmd, joint_ids=self.joint_idx)

                self.scene.write_data_to_sim()
                self.sim.step(render=self.render_enabled)
                self.scene.update(self.physics_dt)

                cur_z = (self._cube.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2])
                self.max_cube_z = torch.maximum(self.max_cube_z, cur_z)

            phase_start = last_cmd.clone()
            if p_name == "LIFT":
                cube_z_after_lift = (self._cube.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]).cpu().numpy()

        # Post-primitive measurements
        cube_pos_after = (self._cube.data.root_pos_w - self.scene.env_origins).cpu().numpy()
        cube_speed_after = torch.linalg.norm(self._cube.data.root_lin_vel_w, dim=-1).cpu().numpy()
        q_grip_after = self._robot.data.joint_pos[:, self.joint_idx_t[5]].cpu().numpy()
        max_z_np = self.max_cube_z.cpu().numpy()

        self.macro_step_count += 1
        rewards = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        terminated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        tray_xy = np.array(self.cfg.tray_goal_pos[:2])
        for i in range(self.num_envs):
            xp, yp, _, _, _, _ = map_primitive_action(actions_np[i], self.cfg)
            pick_err_xy = float(np.linalg.norm(np.array([xp, yp]) - cube_pos_before[i, :2]))
            d_goal_before = float(np.linalg.norm(cube_pos_before[i, :2] - tray_xy))
            d_goal_after = float(np.linalg.norm(cube_pos_after[i, :2] - tray_xy))

            in_tray_xy = bool(
                self.cfg.tray_x_bounds[0] <= cube_pos_after[i, 0] <= self.cfg.tray_x_bounds[1]
                and self.cfg.tray_y_bounds[0] <= cube_pos_after[i, 1] <= self.cfg.tray_y_bounds[1]
            )
            settled = bool(
                in_tray_xy
                and abs(cube_pos_after[i, 2] - self.cfg.tray_goal_pos[2]) < 0.008
                and cube_speed_after[i] < 0.03
                and q_grip_after[i] > 0.25
            )
            fell = bool(cube_pos_after[i, 2] < 0.035)
            lifted = bool(cube_z_after_lift[i] > (self.cfg.cube_init_pos[2] + self.cfg.lift_detect_delta))

            rewards[i] = compute_primitive_reward(
                ik_valid=bool(ik_valid[i]),
                fell_off_table=fell,
                settled_in_tray=settled,
                lifted=lifted,
                pick_err_xy=pick_err_xy,
                d_goal_before=d_goal_before,
                d_goal_after=d_goal_after,
                cube_z_after_lift=float(cube_z_after_lift[i]),
                cube_z_after=float(cube_pos_after[i, 2]),
                initial_cube_z=self.cfg.cube_init_pos[2],
                q_grip_after=float(q_grip_after[i]),
                lift_cap_z=self.cfg.lift_height_cap_z,
            )

            terminated[i] = settled or fell
            truncated[i] = (not terminated[i]) and (self.macro_step_count[i] >= self.cfg.max_macro_steps)

            if terminated[i] or truncated[i]:
                mode = classify_failure_mode(
                    success=settled,
                    fell_off_table=fell,
                    max_cube_z=float(max_z_np[i]),
                    initial_cube_z=self.cfg.cube_init_pos[2],
                    in_tray_xy=in_tray_xy,
                    cube_z=float(cube_pos_after[i, 2]),
                    cube_speed=float(cube_speed_after[i]),
                    gripper_pos=float(q_grip_after[i]),
                )
                self.completed_episodes.append(
                    {
                        "success": settled,
                        "failure_mode": mode,
                        "ep_length": int(self.macro_step_count[i].item()),
                        "max_cube_z": float(max_z_np[i]),
                        "final_dist_to_tray": d_goal_after,
                    }
                )

        done_ids = torch.nonzero(terminated | truncated, as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.reset_idx(done_ids)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)

        return self._get_observations(), rewards, terminated, truncated, {}

    def close(self):
        self.executor.shutdown(wait=False)
