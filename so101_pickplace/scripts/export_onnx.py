"""Export RSL-RL actor policy to ONNX and verify numerical equivalence (.pt vs .onnx)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Export SO-101 policy to ONNX.")
parser.add_argument("--task", type=str, default="Isaac-SO101-PickPlace-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--output_dir", type=str, default=str(Path(__file__).resolve().parents[1] / "deploy"))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

if os.name == "nt":
    args_cli.kit_args += " --/app/vulkan=false"
args_cli.kit_args += " --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

try:
    import gymnasium as gym
    import numpy as np
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_onnx

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / "so101_lab"))
    import so101_lab  # noqa: F401
    from so101_lab.tasks.pick_place.agents.rsl_rl_ppo_cfg import SO101PickPlacePPORunnerCfg
    from so101_lab.tasks.pick_place.pick_place_env_cfg import SO101PickPlaceEnvCfg_PLAY

    env_cfg = SO101PickPlaceEnvCfg_PLAY()
    env_cfg.scene.num_envs = 4
    env_cfg.sim.device = args_cli.device

    agent_cfg = SO101PickPlacePPORunnerCfg()
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy_nn = runner.alg.policy

    out_dir = Path(args_cli.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_policy_as_onnx(policy_nn, path=str(out_dir), filename="policy.onnx")

    # Save sample observation & PyTorch output for standalone ONNXRuntime equivalence check
    obs = env.get_observations()
    obs_test = obs["policy"] if hasattr(obs, "keys") and "policy" in obs else obs
    with torch.inference_mode():
        pt_out = runner.get_inference_policy(device=env.unwrapped.device)(obs).cpu().numpy()
    np.savez(
        out_dir / "onnx_verify_sample.npz",
        obs=obs_test.cpu().numpy().astype(np.float32),
        pt_out=pt_out.astype(np.float32),
    )
    print(f"ONNX_EXPORT_OK: {out_dir / 'policy.onnx'}", flush=True)
    env.close()
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    simulation_app.close(skip_cleanup=True)
