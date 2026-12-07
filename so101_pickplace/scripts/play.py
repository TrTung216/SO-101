"""Play / evaluate a trained RSL-RL checkpoint for SO-101 Pick-and-Place."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play SO-101 Pick-and-Place policy.")
parser.add_argument("--task", type=str, default="Isaac-SO101-PickPlace-Play-v0")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model_*.pt; defaults to latest.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=600)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if os.name == "nt":
    args_cli.kit_args += " --/app/vulkan=false"
args_cli.kit_args += " --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

try:
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / "so101_lab"))
    import so101_lab  # noqa: F401
    from so101_lab.tasks.pick_place.agents.rsl_rl_ppo_cfg import SO101PickPlacePPORunnerCfg
    from so101_lab.tasks.pick_place.pick_place_env_cfg import SO101PickPlaceEnvCfg_PLAY

    env_cfg = SO101PickPlaceEnvCfg_PLAY()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    agent_cfg = SO101PickPlacePPORunnerCfg()
    ckpt_path = args_cli.checkpoint
    if ckpt_path is None:
        log_root = Path(__file__).resolve().parents[1] / "logs" / "rsl_rl" / agent_cfg.experiment_name
        ckpts = sorted(log_root.rglob("model_*.pt"), key=lambda p: p.stat().st_mtime)
        if not ckpts:
            raise FileNotFoundError(f"No checkpoints found under {log_root}")
        ckpt_path = str(ckpts[-1])
        print(f"Using latest checkpoint: {ckpt_path}", flush=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs = env.get_observations()
    for _ in range(args_cli.steps):
        if not simulation_app.is_running():
            break
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
    env.close()
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    simulation_app.close(skip_cleanup=True)
