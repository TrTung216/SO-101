"""RSL-RL PPO runner configuration for SO-101 Pick-and-Place."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class SO101PickPlacePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 4000
    save_interval = 100
    experiment_name = "so101_pick_place"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.65,
        actor_obs_normalization=False,  # Fixed deterministic scaling in env
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0012,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="fixed",
        desired_kl=0.02,
        gamma=0.99,
        lam=0.95,
        max_grad_norm=1.0,
    )
