"""Train SO-101 Pick-and-Place agent using Isaac Lab + RSL-RL."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train SO-101 Pick-and-Place with RSL-RL.")
parser.add_argument("--task", type=str, default="Isaac-SO101-PickPlace-v0")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model_*.pt or 'latest' to resume.")
parser.add_argument("--reset_std", type=float, default=None, help="Optional floor/override for policy action std on resume.")
parser.add_argument("--seed", type=int, default=42)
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
    from isaaclab.utils.io import dump_yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / "so101_lab"))
    import so101_lab  # noqa: F401
    from so101_lab.tasks.pick_place.agents.rsl_rl_ppo_cfg import SO101PickPlacePPORunnerCfg
    from so101_lab.tasks.pick_place.pick_place_env_cfg import SO101PickPlaceEnvCfg

    env_cfg = SO101PickPlaceEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    agent_cfg = SO101PickPlacePPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    log_root = Path(__file__).resolve().parents[1] / "logs" / "rsl_rl" / agent_cfg.experiment_name
    ckpt_path: Path | None = None
    if args_cli.checkpoint is not None:
        if args_cli.checkpoint.lower() == "latest":
            candidates = sorted(log_root.glob("*/model_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not candidates:
                raise FileNotFoundError(f"No checkpoints found under {log_root}")
            ckpt_path = candidates[0]
        else:
            ckpt_path = Path(args_cli.checkpoint).resolve()
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = log_root / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "params").mkdir(exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    if ckpt_path is not None:
        print(f"[INFO] Resuming training from checkpoint: {ckpt_path}", flush=True)
        runner.load(str(ckpt_path), load_optimizer=True)
        runner.alg.learning_rate = agent_cfg.algorithm.learning_rate
        for pg in runner.alg.optimizer.param_groups:
            pg["lr"] = agent_cfg.algorithm.learning_rate
        print(f"[INFO] Applied learning_rate = {agent_cfg.algorithm.learning_rate}", flush=True)
        if args_cli.reset_std is not None and hasattr(runner.alg.policy, "std"):
            with torch.no_grad():
                runner.alg.policy.std.data.clamp_(min=args_cli.reset_std)
            print(f"[INFO] Clamped policy action std >= {args_cli.reset_std}", flush=True)

    dump_yaml(str(log_dir / "params" / "env.yaml"), env_cfg)
    dump_yaml(str(log_dir / "params" / "agent.yaml"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    simulation_app.close(skip_cleanup=True)
