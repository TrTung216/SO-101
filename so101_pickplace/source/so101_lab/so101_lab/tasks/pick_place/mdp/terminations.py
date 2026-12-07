"""Termination terms for SO-101 Pick-and-Place."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv

from .rewards import object_dropped_penalty, success_reward


def task_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    return success_reward(env) > 0.5


def object_dropped(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_dropped_penalty(env) > 0.5
