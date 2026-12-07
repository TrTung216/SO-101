"""Delta joint position action term with in-sim EMA smoothing and 0-1 step delay buffer."""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


class DeltaJointPositionAction(ActionTerm):
    """Cumulative delta joint position target with EMA filter and per-env 0-1 step delay."""

    cfg: DeltaJointPositionActionCfg

    def __init__(self, cfg: DeltaJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._robot = env.scene[cfg.asset_name]
        self._ids, _ = self._robot.find_joints(cfg.joint_names, preserve_order=True)
        n = len(self._ids)
        dev = env.device

        self._raw = torch.zeros((env.num_envs, n), device=dev)
        self._filt = torch.zeros_like(self._raw)
        self._target = torch.zeros_like(self._raw)
        self._scale = torch.tensor(cfg.scale, device=dev, dtype=torch.float32)

        lim = self._robot.data.soft_joint_pos_limits[:, self._ids]
        self._lo = lim[..., 0]
        self._hi = lim[..., 1]

        self._delay = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
        self._buf = torch.zeros((2, env.num_envs, n), device=dev)

    @property
    def action_dim(self) -> int:
        return self._raw.shape[1]

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._target

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions.clamp(-1.0, 1.0)
        a = self.cfg.ema_alpha
        self._filt[:] = a * self._raw + (1.0 - a) * self._filt
        new_t = (self._target + self._filt * self._scale).clamp(self._lo, self._hi)
        # Anti-windup on gripper (last joint): keep target near physical jaw angle so opening has zero dead-zone
        q_grip = self._robot.data.joint_pos[:, self._ids[-1]]
        new_t[:, -1] = torch.clamp(new_t[:, -1], min=q_grip - 0.12, max=q_grip + 0.25).clamp(
            self._lo[:, -1], self._hi[:, -1]
        )
        self._buf = torch.roll(self._buf, shifts=1, dims=0)
        self._buf[0] = new_t
        idx = self._delay.view(1, -1, 1).expand(1, -1, new_t.shape[1])
        self._target[:] = torch.gather(self._buf, 0, idx).squeeze(0)

    def apply_actions(self) -> None:
        self._robot.set_joint_position_target(self._target, joint_ids=self._ids)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        q = self._robot.data.joint_pos[env_ids][:, self._ids]
        self._raw[env_ids] = 0.0
        self._filt[env_ids] = 0.0
        self._target[env_ids] = q
        self._buf[:, env_ids] = q


@configclass
class DeltaJointPositionActionCfg(ActionTermCfg):
    """Configuration for DeltaJointPositionAction."""

    class_type: type = DeltaJointPositionAction
    joint_names: list[str] = MISSING
    scale: list[float] = MISSING
    ema_alpha: float = 0.5
