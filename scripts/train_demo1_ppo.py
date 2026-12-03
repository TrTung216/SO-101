"""Baseline PPO training for Demo 1 SO-101 single-cube pick-and-place."""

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
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--iterations", type=int, default=120)
parser.add_argument("--rollout_steps", type=int, default=48)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--minibatches", type=int, default=4)
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--gae_lambda", type=float, default=0.95)
parser.add_argument("--clip_eps", type=float, default=0.2)
parser.add_argument("--target_kl", type=float, default=0.025)
parser.add_argument("--ent_coef", type=float, default=0.0005)
parser.add_argument("--vf_coef", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--cube_jitter", type=float, default=0.015)
parser.add_argument("--episode_seconds", type=float, default=24.0)
parser.add_argument("--run_dir", type=str, default=None)
parser.add_argument("--checkpoint_dir", type=str, default=None)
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


try:
    from ppo_agent import ActorCritic, compute_gae
    from so101_pick_place_env import SO101PickPlaceEnv, SO101PickPlaceEnvCfg

    set_seed(args.seed)

    env_cfg = SO101PickPlaceEnvCfg()
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.cube_xy_jitter = args.cube_jitter
    env_cfg.sim.device = args.device
    env_cfg.episode_length_s = args.episode_seconds
    if not args.headless:
        env_cfg.scene.clone_in_fabric = False
        env_cfg.viewer.eye = (0.78, -0.65, 0.75)
        env_cfg.viewer.lookat = (0.18, 0.0, 0.12)

    env = SO101PickPlaceEnv(env_cfg)
    device = env.device
    obs_dim = env.cfg.observation_space
    act_dim = env.cfg.action_space

    agent = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    root_dir = Path(__file__).resolve().parents[1]
    run_dir = Path(args.run_dir) if args.run_dir else root_dir / 'logs' / 'runs' / time.strftime('ppo_%Y%m%d_%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else run_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    metrics_csv = run_dir / "demo1_ppo_metrics.csv"
    summary_json = run_dir / "demo1_ppo_summary.json"
    (run_dir / 'arguments.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    import shutil
    for name in ['train_demo1_ppo.py', 'eval_demo1_ppo.py', 'ppo_agent.py', 'so101_pick_place_env.py']:
        shutil.copy2(root_dir / 'scripts' / name, run_dir / name)

    obs_dict, _ = env.reset()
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

    best_score = (-float("inf"), -float("inf"))
    total_env_steps = 0
    history: list[dict] = []

    with open(metrics_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "iteration",
                "env_steps",
                "mean_return",
                "mean_episode_length",
                "success_rate",
                "policy_loss",
                "value_loss",
                "entropy",
                "fps",
                "initial_ratio_error",
            ],
        )
        writer.writeheader()

        for it in range(1, args.iterations + 1):
            t0 = time.perf_counter()
            agent.eval()
            # Freeze normalization throughout collection AND all PPO epochs.
            agent.obs_norm.update(obs if it == 1 else obs_buf.reshape(batch_size, obs_dim))
            for t in range(T):
                obs_buf[t] = obs
                with torch.no_grad():
                    action, logp, _, value = agent.get_action_and_value(obs)
                act_buf[t] = action
                logp_buf[t] = logp
                val_buf[t] = value

                next_obs_dict, rewards, terminated, truncated, extras = env.step(torch.clamp(action, -1.0, 1.0))
                dones = (terminated | truncated).float()

                rew_buf[t] = rewards
                if extras['timeout_observation'] is not None:
                    with torch.no_grad():
                        _, terminal_value = agent.forward_normalized(extras['timeout_observation'])
                    rew_buf[t] += args.gamma * terminal_value * (truncated & ~terminated)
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
                total_env_steps += N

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
            with torch.no_grad():
                _, replay_logp, _, _ = agent.get_action_and_value(b_obs, b_act)
                ratio_error = float((torch.exp(replay_logp - b_logp) - 1).abs().max())
                if ratio_error > 1e-4:
                    raise RuntimeError(f'PPO rollout replay ratio changed before update: {ratio_error}')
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
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        approx_kls.append(float(approx_kl.item()))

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

            dt_iter = max(1e-6, time.perf_counter() - t0)
            fps = batch_size / dt_iter
            mean_ret = float(np.mean(recent_returns)) if recent_returns else float(rew_buf.sum(dim=0).mean().item())
            mean_len = float(np.mean(recent_lengths)) if recent_lengths else float(T)
            succ_rate = float(np.mean(recent_success)) if recent_success else 0.0

            row = {
                "iteration": it,
                "env_steps": total_env_steps,
                "mean_return": round(mean_ret, 3),
                "mean_episode_length": round(mean_len, 2),
                "success_rate": round(succ_rate, 4),
                "policy_loss": round(float(np.mean(pg_losses)), 5),
                "value_loss": round(float(np.mean(vf_losses)), 5),
                "entropy": round(float(np.mean(entropies)), 4),
                "fps": round(fps, 1),
                "initial_ratio_error": ratio_error,
            }
            history.append(row)
            writer.writerow(row)
            f_csv.flush()

            ckpt_payload = {
                "model_state_dict": agent.state_dict(),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "seed": args.seed,
                "iteration": it,
                "env_steps": total_env_steps,
                "mean_return": mean_ret,
                "success_rate": succ_rate,
                "config": {
                    "physics_hz": 60,
                    "control_hz": 30,
                    "decimation": 2,
                    "cube_jitter": args.cube_jitter,
                    "episode_length_s": args.episode_seconds,
                    "normalization": "frozen_per_rollout",
                    "timeout_bootstrap": True,
                },
            }
            torch.save(ckpt_payload, ckpt_dir / "demo1_ppo_latest.pt")

            score = (succ_rate, mean_ret)
            best_path = ckpt_dir / "demo1_ppo_best.pt"
            if not best_path.exists() or (recent_returns and score > best_score):
                if recent_returns:
                    best_score = score
                torch.save(ckpt_payload, best_path)

            if it == 1 or it % 5 == 0 or it == args.iterations:
                print(
                    f"[PPO iter {it:03d}/{args.iterations}] steps={total_env_steps} "
                    f"ret={mean_ret:.2f} len={mean_len:.1f} succ={succ_rate*100:.1f}% "
                    f"pg={row['policy_loss']:.4f} vf={row['value_loss']:.3f} fps={fps:.0f}",
                    flush=True,
                )

    summary = {
        "seed": args.seed,
        "num_envs": args.num_envs,
        "iterations": args.iterations,
        "total_env_steps": total_env_steps,
        "final_mean_return": history[-1]["mean_return"] if history else 0.0,
        "final_success_rate": history[-1]["success_rate"] if history else 0.0,
        "recent_failure_modes": dict(Counter(recent_modes)),
        "best_checkpoint": str(ckpt_dir / "demo1_ppo_best.pt"),
        "latest_checkpoint": str(ckpt_dir / "demo1_ppo_latest.pt"),
        "metrics_csv": str(metrics_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("TRAIN_DONE:", json.dumps(summary), flush=True)
    env.close()
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close(skip_cleanup=True)
