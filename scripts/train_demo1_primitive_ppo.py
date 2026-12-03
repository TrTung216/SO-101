"""Baseline PPO training for Option 2 (High-level Pick-and-Place Primitives) on SO-101."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--iterations", type=int, default=22)
parser.add_argument("--rollout_steps", type=int, default=6)
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--minibatches", type=int, default=4)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--gamma", type=float, default=0.95)
parser.add_argument("--gae_lambda", type=float, default=0.95)
parser.add_argument("--clip_eps", type=float, default=0.2)
parser.add_argument("--target_kl", type=float, default=0.03)
parser.add_argument("--ent_coef", type=float, default=0.002)
parser.add_argument("--vf_coef", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--cube_jitter", type=float, default=0.020)
parser.add_argument(
    "--checkpoint_dir",
    type=str,
    default=str(Path(__file__).resolve().parents[1] / "logs" / "checkpoints"),
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
from primitive_utils import MAX_MACRO_STEPS
if args.rollout_steps < 2 * MAX_MACRO_STEPS:
    parser.error(f"--rollout_steps must be at least {2 * MAX_MACRO_STEPS}")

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
    from ppo_agent import ActorCritic, compute_gae
    from so101_primitive_env import SO101PrimitiveEnv, SO101PrimitiveEnvCfg

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    env_cfg = SO101PrimitiveEnvCfg(
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        cube_xy_jitter=args.cube_jitter,
    )
    env = SO101PrimitiveEnv(env_cfg, render=not args.headless)
    device = env.device
    obs_dim = env_cfg.observation_space
    act_dim = env_cfg.action_space

    agent = ActorCritic(obs_dim, act_dim, hidden_dims=(128, 128)).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    root_dir = Path(__file__).resolve().parents[1]
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = root_dir / "logs" / "demo1_primitive_ppo_metrics.csv"
    summary_json = root_dir / "logs" / "demo1_primitive_ppo_summary.json"

    obs_dict, _ = env.reset(seed=args.seed)
    obs = obs_dict["policy"]

    T = args.rollout_steps
    N = args.num_envs
    batch_size = T * N
    minibatch_size = max(1, batch_size // args.minibatches)

    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    act_buf = torch.zeros((T, N, act_dim), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    running_ep_ret = torch.zeros(N, device=device)
    recent_returns: deque[float] = deque(maxlen=100)
    recent_lengths: deque[int] = deque(maxlen=100)
    recent_success: deque[bool] = deque(maxlen=100)
    recent_modes: deque[str] = deque(maxlen=100)

    best_score = -float("inf")
    total_macro_steps = 0
    history: list[dict] = []

    with open(metrics_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "iteration",
                "macro_steps",
                "mean_return",
                "mean_episode_length",
                "success_rate",
                "policy_loss",
                "value_loss",
                "entropy",
                "elapsed_s",
            ],
        )
        writer.writeheader()

        for it in range(1, args.iterations + 1):
            t0 = time.perf_counter()
            agent.eval()
            for t in range(T):
                obs_buf[t] = obs
                agent.obs_norm.update(obs)
                with torch.no_grad():
                    action, logp, _, value = agent.get_action_and_value(obs)
                act_buf[t] = action
                logp_buf[t] = logp
                val_buf[t] = value

                next_obs_dict, rewards, terminated, truncated, _ = env.step(torch.clamp(action, -1.0, 1.0))
                dones = (terminated | truncated).float()
                rew_buf[t] = rewards
                done_buf[t] = dones
                running_ep_ret += rewards

                done_ids = torch.nonzero(terminated | truncated, as_tuple=False).squeeze(-1).tolist()
                for idx in done_ids:
                    recent_returns.append(float(running_ep_ret[idx].item()))
                    running_ep_ret[idx] = 0.0

                while env.completed_episodes:
                    ep = env.completed_episodes.pop(0)
                    recent_lengths.append(ep["ep_length"])
                    recent_success.append(ep["success"])
                    recent_modes.append(ep["failure_mode"])

                obs = next_obs_dict["policy"]
                total_macro_steps += N

            with torch.no_grad():
                _, _, _, next_value = agent.get_action_and_value(obs)
            advantages, returns = compute_gae(rew_buf, val_buf, done_buf, next_value, args.gamma, args.gae_lambda)

            frac = 1.0 - (it - 1) / max(1, args.iterations)
            optimizer.param_groups[0]["lr"] = max(1e-4, args.lr * frac)

            b_obs = obs_buf.reshape(batch_size, obs_dim)
            b_act = act_buf.reshape(batch_size, act_dim)
            b_logp = logp_buf.reshape(batch_size)
            b_val = val_buf.reshape(batch_size)
            b_adv = advantages.reshape(batch_size)
            b_ret = returns.reshape(batch_size)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            agent.train()
            pg_losses, vf_losses, entropies = [], [], []
            for _ in range(args.epochs):
                perm = torch.randperm(batch_size, device=device)
                approx_kls = []
                for start in range(0, batch_size, minibatch_size):
                    mb = perm[start : start + minibatch_size]
                    _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[mb], b_act[mb])
                    logratio = new_logp - b_logp[mb]
                    ratio = torch.exp(logratio)
                    with torch.no_grad():
                        approx_kls.append(float(((ratio - 1.0) - logratio).mean().item()))

                    surr1 = ratio * b_adv[mb]
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * b_adv[mb]
                    pg_loss = -torch.min(surr1, surr2).mean()
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -args.clip_eps, args.clip_eps)
                    vf_loss = 0.5 * torch.maximum((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    ent = entropy.mean()
                    loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * ent

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    entropies.append(float(ent.item()))
                if args.target_kl > 0 and float(np.mean(approx_kls)) > args.target_kl:
                    break

            elapsed = time.perf_counter() - t0
            mean_ret = float(np.mean(recent_returns)) if recent_returns else float(rew_buf.sum(dim=0).mean().item())
            mean_len = float(np.mean(recent_lengths)) if recent_lengths else float(T)
            succ_rate = float(np.mean(recent_success)) if recent_success else 0.0

            row = {
                "iteration": it,
                "macro_steps": total_macro_steps,
                "mean_return": round(mean_ret, 3),
                "mean_episode_length": round(mean_len, 2),
                "success_rate": round(succ_rate, 4),
                "policy_loss": round(float(np.mean(pg_losses)), 5),
                "value_loss": round(float(np.mean(vf_losses)), 5),
                "entropy": round(float(np.mean(entropies)), 4),
                "elapsed_s": round(elapsed, 2),
            }
            history.append(row)
            writer.writerow(row)
            f_csv.flush()

            ckpt_payload = {
                "model_state_dict": agent.state_dict(),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden_dims": (128, 128),
                "seed": args.seed,
                "iteration": it,
                "macro_steps": total_macro_steps,
                "mean_return": mean_ret,
                "success_rate": succ_rate,
                "mode": "option2_primitives",
                "config": {
                    "physics_hz": 60,
                    "control_hz": 30,
                    "decimation": 2,
                    "cube_jitter": args.cube_jitter,
                },
            }
            torch.save(ckpt_payload, ckpt_dir / "demo1_primitive_latest.pt")

            score = succ_rate * 1000.0 + mean_ret
            best_path = ckpt_dir / "demo1_primitive_best.pt"
            if not best_path.exists() or (recent_returns and score > best_score):
                if recent_returns:
                    best_score = score
                torch.save(ckpt_payload, best_path)

            print(
                f"[Opt2 PPO iter {it:02d}/{args.iterations}] macro_steps={total_macro_steps} "
                f"ret={mean_ret:.2f} len={mean_len:.2f} succ={succ_rate*100:.1f}% "
                f"vf={row['value_loss']:.3f} t={elapsed:.1f}s",
                flush=True,
            )

    summary = {
        "mode": "option2_primitives",
        "seed": args.seed,
        "num_envs": args.num_envs,
        "iterations": args.iterations,
        "total_macro_steps": total_macro_steps,
        "final_mean_return": history[-1]["mean_return"] if history else 0.0,
        "final_success_rate": history[-1]["success_rate"] if history else 0.0,
        "recent_failure_modes": dict(Counter(recent_modes)),
        "best_checkpoint": str(ckpt_dir / "demo1_primitive_best.pt"),
        "latest_checkpoint": str(ckpt_dir / "demo1_primitive_latest.pt"),
        "metrics_csv": str(metrics_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("OPT2_TRAIN_DONE:", json.dumps(summary), flush=True)
    env.close()
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close(skip_cleanup=True)
