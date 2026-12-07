"""System ID helper: log 30 Hz step response (0 -> 0.3 rad) in Isaac Lab for PD tuning."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Simulate step response for SO-101 System ID.")
parser.add_argument("--joint", type=str, default="shoulder_lift")
parser.add_argument("--step_rad", type=float, default=0.3)
parser.add_argument("--seconds", type=float, default=2.0)
parser.add_argument("--output", type=str, default=str(Path(__file__).resolve().parents[2] / "logs" / "sysid_sim.csv"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

if os.name == "nt":
    args_cli.kit_args += " --/app/vulkan=false"
args_cli.kit_args += " --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

try:
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from isaaclab.sim import SimulationCfg, SimulationContext

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source" / "so101_lab"))
    from so101_lab.assets import SO101_CFG

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device=args_cli.device))
    mat = sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6, restitution=0.0)
    g = sim_utils.CuboidCfg(size=(10.0, 10.0, 0.1), collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=mat)
    g.func("/World/GroundPlane", g, translation=(0.0, 0.0, -0.05))
    sim_utils.DomeLightCfg(intensity=1500.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=1500.0))

    robot = Articulation(SO101_CFG.replace(prim_path="/World/Robot"))
    sim.reset()
    robot.reset()

    j_idx = robot.joint_names.index(args_cli.joint)
    q_base = torch.zeros_like(robot.data.default_joint_pos)
    robot.write_joint_state_to_sim(q_base, torch.zeros_like(q_base))
    target = q_base.clone()

    out_path = Path(args_cli.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_ctrl_steps = int(args_cli.seconds * 30)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "target_rad", "measured_rad"])
        for k in range(n_ctrl_steps):
            if k >= 5:
                target[0, j_idx] = args_cli.step_rad
            robot.set_joint_position_target(target)
            for _ in range(4):  # 120 Hz physics / 30 Hz control
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(1.0 / 120.0)
            w.writerow([round((k + 1) / 30.0, 4), float(target[0, j_idx]), float(robot.data.joint_pos[0, j_idx])])
    print(f"SYSID_SIM_DONE: {out_path}", flush=True)
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    simulation_app.close(skip_cleanup=True)
