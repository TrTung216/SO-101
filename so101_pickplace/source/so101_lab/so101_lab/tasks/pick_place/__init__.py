"""Gym registration for SO-101 Pick-and-Place task."""

import gymnasium as gym

from . import agents
from .pick_place_env_cfg import SO101PickPlaceEnvCfg, SO101PickPlaceEnvCfg_PLAY

gym.register(
    id="Isaac-SO101-PickPlace-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SO101PickPlaceEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SO101PickPlacePPORunnerCfg",
    },
)

gym.register(
    id="Isaac-SO101-PickPlace-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": SO101PickPlaceEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SO101PickPlacePPORunnerCfg",
    },
)
