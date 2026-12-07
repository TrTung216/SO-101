"""SO-101 5-DOF + gripper ArticulationCfg aligned with STS3215 actuator parameters."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

_PROJECT_DIR = Path(__file__).resolve().parents[4]
_CUSTOM_USD = _PROJECT_DIR / "assets" / "so101" / "so101.usd"
_FALLBACK_USD = _PROJECT_DIR.parent / "assets" / "robots" / "so101_follower.usd"
SO101_USD_PATH = str(_CUSTOM_USD if _CUSTOM_USD.exists() else _FALLBACK_USD)

SO101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=SO101_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True,
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),  # 180 deg around Z: robot faces +Y, right side is +X (matches real desk)
        joint_pos={
            "shoulder_pan": 0.8,
            "shoulder_lift": -0.4,
            "elbow_flex": 0.8,
            "wrist_flex": 0.9,
            "wrist_roll": 0.0,
            "gripper": 0.8,
        },
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "arm_big": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan", "shoulder_lift", "elbow_flex"],
            effort_limit_sim=2.5,
            velocity_limit_sim=4.0,
            stiffness=18.0,
            damping=1.0,
            friction=0.08,
            armature=0.02,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["wrist_flex", "wrist_roll"],
            effort_limit_sim=2.0,
            velocity_limit_sim=4.0,
            stiffness=10.0,
            damping=0.6,
            friction=0.05,
            armature=0.01,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            effort_limit_sim=1.0,
            velocity_limit_sim=3.0,
            stiffness=12.0,
            damping=0.5,
            friction=0.1,
            armature=0.005,
        ),
    },
)
