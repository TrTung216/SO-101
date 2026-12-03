"""Separate evaluation script for Option 2 (High-level Pick-and-Place Primitives) checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--checkpoint",
    type=str,
    default=str(Path(__file__).resolve().parents[1] / "logs" / "checkpoints" / "demo1_primitive_best.pt"),
)
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--cube_jitter", type=float, default=0.020)
parser.add_argument(
    "--output",
    type=str,
    default=str(Path(__file__).resolve().parents[1] / "logs" / "demo1_primitive_ppo_eval.json"),
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if os.name == "nt":
    args.kit_args += " --/app/vulkan=false"
args.kit_args += " --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"

launcher = AppLauncher(
    vars(args),
    width=800,
    height=600,
    window_width=1024,
    window_height=768,
    multi_gpu=False,
    anti_aliasing=0,
)
app = launcher.app

try:
    from ppo_agent import ActorCritic
    from so101_primitive_env import SO101PrimitiveEnv, SO101PrimitiveEnvCfg

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)

    env_cfg = SO101PrimitiveEnvCfg(
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        cube_xy_jitter=args.cube_jitter,
    )
    env = SO101PrimitiveEnv(env_cfg, render=not args.headless)
    hidden = tuple(ckpt.get("hidden_dims", (128, 128)))
    agent = ActorCritic(ckpt["obs_dim"], ckpt["act_dim"], hidden_dims=hidden).to(env.device)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()

    obs_dict, _ = env.reset(seed=args.seed)
    obs = obs_dict["policy"]

    running_ret = torch.zeros(args.num_envs, device=env.device)
    ep_returns: list[float] = []
    ep_records: list[dict] = []

    while len(ep_records) < args.episodes and app.is_running():
        action = agent.act_deterministic(obs)
        next_obs_dict, rewards, terminated, truncated, _ = env.step(action)
        running_ret += rewards

        done_ids = torch.nonzero(terminated | truncated, as_tuple=False).squeeze(-1).tolist()
        for idx in done_ids:
            ep_returns.append(float(running_ret[idx].item()))
            running_ret[idx] = 0.0

        while env.completed_episodes and len(ep_records) < args.episodes:
            ep = env.completed_episodes.pop(0)
            ep["ep_return"] = ep_returns[len(ep_records)] if len(ep_records) < len(ep_returns) else 0.0
            ep_records.append(ep)

        obs = next_obs_dict["policy"]

    returns_arr = [r["ep_return"] for r in ep_records]
    lengths_arr = [r["ep_length"] for r in ep_records]
    success_arr = [1.0 if r["success"] else 0.0 for r in ep_records]
    modes = dict(Counter(r["failure_mode"] for r in ep_records))

    report = {
        "mode": "option2_primitives",
        "checkpoint": str(ckpt_path),
        "train_seed": ckpt.get("seed"),
        "eval_seed": args.seed,
        "episodes_evaluated": len(ep_records),
        "success_rate": round(float(np.mean(success_arr)), 4) if ep_records else 0.0,
        "mean_return": round(float(np.mean(returns_arr)), 3) if ep_records else 0.0,
        "std_return": round(float(np.std(returns_arr)), 3) if ep_records else 0.0,
        "mean_episode_length": round(float(np.mean(lengths_arr)), 2) if ep_records else 0.0,
        "failure_modes": modes,
        "episodes": ep_records,
    }
    out_path = Path(args.output)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("OPT2_EVAL_RESULT:", json.dumps({k: v for k, v in report.items() if k != "episodes"}), flush=True)
    env.close()
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close(skip_cleanup=True)
