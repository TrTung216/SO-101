"""ManagerBasedRLEnvCfg for SO-101 Pick-and-Place (120 Hz physics / 30 Hz control)."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from so101_lab.assets import SO101_CFG
from . import mdp
from .mdp.observations import JOINTS_ORDER

_MAT = sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6, restitution=0.0)


def _tray_part_cfg(prim_name: str, size: tuple[float, float, float], pos: tuple[float, float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_MAT,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.82, 0.22, 0.22)),
        ),
    )


@configclass
class SO101PickPlaceSceneCfg(InteractiveSceneCfg):
    """Scene with SO-101, table (top z=0.0), 30mm cube, and 5-part kinematic tray."""

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.07)),
        spawn=sim_utils.CuboidCfg(
            size=(50.0, 50.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.15, 0.15)),
            physics_material=_MAT,
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.8, 0.8, 0.8), intensity=2000.0),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.01)),
        spawn=sim_utils.CuboidCfg(
            size=(0.8, 0.8, 0.02),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.30, 0.16)),
            physics_material=_MAT,
        ),
    )

    robot: ArticulationCfg = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.16, 0.05, 0.0155)),
        spawn=sim_utils.CuboidCfg(
            size=(0.03, 0.03, 0.03),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.060),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=_MAT,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.45, 0.90)),
        ),
    )

    # 100x100 mm inner tray, 25 mm wall height, 5 mm wall thickness
    tray_base: RigidObjectCfg = _tray_part_cfg("TrayBase", (0.110, 0.110, 0.006), (0.11, 0.20, 0.003))
    tray_front: RigidObjectCfg = _tray_part_cfg("TrayFront", (0.110, 0.005, 0.025), (0.11, 0.150, 0.0125))
    tray_back: RigidObjectCfg = _tray_part_cfg("TrayBack", (0.110, 0.005, 0.025), (0.11, 0.250, 0.0125))
    tray_left: RigidObjectCfg = _tray_part_cfg("TrayLeft", (0.005, 0.100, 0.025), (0.060, 0.20, 0.0125))
    tray_right: RigidObjectCfg = _tray_part_cfg("TrayRight", (0.005, 0.100, 0.025), (0.160, 0.20, 0.0125))

    # Contact sensors for grasp verification and table collision penalty
    gripper_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        track_air_time=False,
    )
    jaw_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/jaw",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        track_air_time=False,
    )
    arm_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        track_air_time=False,
    )


@configclass
class ActionsCfg:
    """Cumulative delta joint position at 30 Hz with in-sim EMA and 0-1 step delay."""

    arm_action: mdp.DeltaJointPositionActionCfg = mdp.DeltaJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINTS_ORDER,
        scale=[0.05, 0.05, 0.05, 0.05, 0.05, 0.10],
        ema_alpha=0.5,
    )


@configclass
class ObservationsCfg:
    """Asymmetric Actor-Critic observations (Actor = 28D real-world observable, Critic = 39D privileged)."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_norm, noise=Unoise(n_min=-0.01, n_max=0.01))
        tcp_pos = ObsTerm(func=mdp.pos_in_base, params={"entity_cfg": SceneEntityCfg("robot"), "use_tcp": True})
        tcp_quat = ObsTerm(func=mdp.quat_in_base, params={"entity_cfg": SceneEntityCfg("robot"), "use_tcp": True})
        obj_pos = ObsTerm(
            func=mdp.pos_in_base,
            params={"entity_cfg": SceneEntityCfg("object")},
            noise=Unoise(n_min=-0.005, n_max=0.005),
        )
        tcp_to_obj = ObsTerm(
            func=mdp.rel_pos_scaled,
            params={"a_cfg": SceneEntityCfg("robot"), "b_cfg": SceneEntityCfg("object"), "scale": 1.0 / 0.3, "a_is_tcp": True},
            noise=Unoise(n_min=-0.015, n_max=0.015),
        )
        obj_to_tray = ObsTerm(
            func=mdp.rel_pos_scaled,
            params={"a_cfg": SceneEntityCfg("object"), "b_cfg": SceneEntityCfg("tray_base"), "scale": 1.0 / 0.3},
            noise=Unoise(n_min=-0.015, n_max=0.015),
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_norm)
        joint_vel = ObsTerm(func=mdp.joint_vel_scaled, params={"scale": 0.1})
        tcp_pos = ObsTerm(func=mdp.pos_in_base, params={"entity_cfg": SceneEntityCfg("robot"), "use_tcp": True})
        tcp_quat = ObsTerm(func=mdp.quat_in_base, params={"entity_cfg": SceneEntityCfg("robot"), "use_tcp": True})
        obj_pos = ObsTerm(func=mdp.pos_in_base, params={"entity_cfg": SceneEntityCfg("object")})
        obj_vel = ObsTerm(func=mdp.object_lin_vel_b)
        tcp_to_obj = ObsTerm(
            func=mdp.rel_pos_scaled,
            params={"a_cfg": SceneEntityCfg("robot"), "b_cfg": SceneEntityCfg("object"), "scale": 1.0 / 0.3, "a_is_tcp": True},
        )
        obj_to_tray = ObsTerm(
            func=mdp.rel_pos_scaled,
            params={"a_cfg": SceneEntityCfg("object"), "b_cfg": SceneEntityCfg("tray_base"), "scale": 1.0 / 0.3},
        )
        finger_forces = ObsTerm(func=mdp.finger_contact_forces_obs)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Domain Randomization and scene reset events."""

    reset_robot = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)},
    )
    reset_obj_tray = EventTerm(
        func=mdp.reset_object_and_tray,
        mode="reset",
    )
    randomize_delay = EventTerm(
        func=mdp.randomize_action_delay,
        mode="reset",
        params={"term_name": "arm_action", "max_delay": 1},
    )
    randomize_obj_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (0.020, 0.150),
            "operation": "abs",
        },
    )
    randomize_obj_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": (0.5, 1.2),
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    randomize_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.7, 1.3),
            "damping_distribution_params": (0.7, 1.3),
            "operation": "scale",
        },
    )
    randomize_joint_friction = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.5, 2.0),
            "armature_distribution_params": (0.5, 2.0),
            "operation": "scale",
        },
    )


@configclass
class RewardsCfg:
    """Staged rewards for reaching, grasping, lifting, placing, and hardware-safe regularization."""

    reaching = RewTerm(func=mdp.reaching_reward, weight=2.0, params={"std": 0.10})
    grasp_closure = RewTerm(func=mdp.grasp_closure_reward, weight=1.5, params={"dist_th": 0.04})
    grasp_bonus = RewTerm(func=mdp.grasp_bonus, weight=2.0)
    lift = RewTerm(func=mdp.lift_reward, weight=15.0, params={"minimal_height": 0.025})
    place_coarse = RewTerm(func=mdp.place_progress, weight=16.0, params={"std": 0.30, "minimal_height": 0.025})
    place_fine = RewTerm(func=mdp.place_progress, weight=8.0, params={"std": 0.05, "minimal_height": 0.025})
    lower_to_tray = RewTerm(func=mdp.lower_to_tray_reward, weight=6.0, params={"xy_th": 0.040, "std": 0.03})
    release_in_tray = RewTerm(func=mdp.release_in_tray_reward, weight=15.0, params={"low_z_tol": 0.012})
    retreat_in_tray = RewTerm(func=mdp.retreat_in_tray_reward, weight=35.0, params={"low_z_tol": 0.012})
    hold_in_tray = RewTerm(func=mdp.hold_in_tray_penalty, weight=-12.0, params={"low_z_tol": 0.012})
    success = RewTerm(func=mdp.success_reward, weight=18000.0)

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.15)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.02)
    table_collision = RewTerm(func=mdp.table_collision_penalty, weight=-1.0, params={"force_th": 5.0})
    joint_limits = RewTerm(func=mdp.joint_limit_violation, weight=-0.5, params={"margin": 0.03})
    object_dropped = RewTerm(func=mdp.object_dropped_penalty, weight=-10.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.task_success)
    object_dropped = DoneTerm(func=mdp.object_dropped)


@configclass
class SO101PickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    """SO-101 Pick-and-Place environment configuration (30 Hz control, 120 Hz physics)."""

    scene: SO101PickPlaceSceneCfg = SO101PickPlaceSceneCfg(num_envs=512, env_spacing=1.2)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 4
        self.episode_length_s = 10.0  # 300 control steps @ 30 Hz
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.viewer.eye = (0.45, -0.25, 0.45)
        self.viewer.lookat = (0.10, 0.12, 0.05)


@configclass
class SO101PickPlaceEnvCfg_PLAY(SO101PickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
