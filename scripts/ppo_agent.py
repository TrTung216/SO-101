"""Pure-PyTorch vectorized PPO components and Demo 1 RL diagnostics (no Isaac Sim dependency)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


def classify_failure_mode(
    success: bool,
    fell_off_table: bool,
    max_cube_z: float,
    initial_cube_z: float,
    in_tray_xy: bool,
    cube_z: float,
    cube_speed: float,
    gripper_pos: float,
) -> str:
    """Classify terminal episode outcome for Demo 1 evaluation diagnostics."""
    if success:
        return "success"
    if fell_off_table:
        return "fell_off_table"
    if max_cube_z < initial_cube_z + 0.020:
        return "never_grasped"
    if not in_tray_xy:
        return "dropped_during_transfer" if cube_z < initial_cube_z + 0.025 else "outside_tray"
    if gripper_pos <= 0.25 or cube_speed >= 0.03:
        return "not_released_or_unstable"
    return "incomplete_settle"


class RunningMeanStd(nn.Module):
    """Welford/parallel running mean and variance tracker for observation normalization."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)

        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        normed = (x - self.mean) / torch.sqrt(self.var + 1e-8)
        return torch.clamp(normed, -clip, clip)


def _ortho_init(layer: nn.Linear, std: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    """Gaussian MLP Actor-Critic with built-in observation normalization."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: tuple[int, ...] = (256, 256, 128)):
        super().__init__()
        self.obs_norm = RunningMeanStd((obs_dim,))

        actor_layers: list[nn.Module] = []
        critic_layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            actor_layers.extend([_ortho_init(nn.Linear(in_dim, h), std=2**0.5), nn.ELU()])
            critic_layers.extend([_ortho_init(nn.Linear(in_dim, h), std=2**0.5), nn.ELU()])
            in_dim = h

        actor_layers.append(_ortho_init(nn.Linear(in_dim, act_dim), std=0.01))
        critic_layers.append(_ortho_init(nn.Linear(in_dim, 1), std=1.0))

        self.actor_net = nn.Sequential(*actor_layers)
        self.critic_net = nn.Sequential(*critic_layers)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.8))

    def forward_normalized(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.obs_norm.normalize(obs)
        return self.actor_net(x), self.critic_net(x).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, value = self.forward_normalized(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.0)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, value

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward_normalized(obs)
        return torch.clamp(mean, -1.0, 1.0)


@torch.no_grad()
def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation across (T, N) rollout tensors."""
    T, N = rewards.shape
    advantages = torch.zeros((T, N), device=rewards.device, dtype=rewards.dtype)
    last_gae = torch.zeros(N, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        next_val = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns
