"""Offline CPU unit tests for Demo 1 RL components and timing contract."""

import unittest
import torch

from demo1_contract import load_contract
from ppo_agent import ActorCritic, classify_failure_mode, compute_gae
from primitive_utils import PrimitiveBounds, compute_primitive_reward, map_primitive_action


class Demo1RLTests(unittest.TestCase):
    def test_contract_60hz_30hz_decimation_2(self):
        c = load_contract()
        self.assertEqual(c["physics_hz"], 60)
        self.assertEqual(c["control_hz"], 30)
        self.assertEqual(c["physics_hz"] // c["control_hz"], 2)

    def test_actor_critic_shapes_and_deterministic_bounds(self):
        agent = ActorCritic(obs_dim=34, act_dim=6)
        obs = torch.randn(8, 34)
        agent.obs_norm.update(obs)
        act, logp, ent, val = agent.get_action_and_value(obs)
        self.assertEqual(act.shape, (8, 6))
        self.assertEqual(logp.shape, (8,))
        self.assertEqual(ent.shape, (8,))
        self.assertEqual(val.shape, (8,))

        det = agent.act_deterministic(obs)
        self.assertEqual(det.shape, (8, 6))
        self.assertTrue(torch.all(det <= 1.0) and torch.all(det >= -1.0))

    def test_compute_gae_terminal_reset(self):
        rewards = torch.ones((3, 2))
        values = torch.zeros((3, 2))
        dones = torch.tensor([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
        next_value = torch.full((2,), 2.0)
        adv, ret = compute_gae(rewards, values, dones, next_value, gamma=0.9, gae_lambda=0.5)
        self.assertEqual(adv.shape, (3, 2))
        self.assertEqual(ret.shape, (3, 2))
        self.assertAlmostEqual(float(adv[0, 1]), 1.0, places=5)
        self.assertAlmostEqual(float(adv[2, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(adv[2, 1]), 1.0 + 0.9 * 2.0, places=5)

    def test_failure_mode_classifier(self):
        self.assertEqual(
            classify_failure_mode(True, False, 0.14, 0.057, True, 0.061, 0.005, 0.7),
            "success",
        )
        self.assertEqual(
            classify_failure_mode(False, True, 0.08, 0.057, False, 0.01, 0.5, 0.0),
            "fell_off_table",
        )
        self.assertEqual(
            classify_failure_mode(False, False, 0.06, 0.057, False, 0.057, 0.0, 0.8),
            "never_grasped",
        )
        self.assertEqual(
            classify_failure_mode(False, False, 0.13, 0.057, False, 0.06, 0.0, 0.8),
            "dropped_during_transfer",
        )
        self.assertEqual(
            classify_failure_mode(False, False, 0.13, 0.057, True, 0.061, 0.01, 0.0),
            "not_released_or_unstable",
        )

    def test_option2_action_mapping_and_anti_trap_reward(self):
        bounds = PrimitiveBounds()
        xp, yp, tp, xd, yd, td = map_primitive_action([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], bounds)
        self.assertAlmostEqual(xp, 0.17)
        self.assertAlmostEqual(yp, -0.13)
        self.assertAlmostEqual(tp, 0.0)
        self.assertAlmostEqual(xd, 0.265)
        self.assertAlmostEqual(yd, 0.052)
        self.assertAlmostEqual(td, 0.0)

        # Height reward must be capped strictly at z=0.11 m (no reward gain for hovering at 0.25 m)
        r_cap = compute_primitive_reward(True, False, False, True, 0.0, 0.21, 0.21, 0.11, 0.11, 0.057, -0.1)
        r_high = compute_primitive_reward(True, False, False, True, 0.0, 0.21, 0.21, 0.25, 0.25, 0.057, -0.1)
        self.assertAlmostEqual(r_cap, r_high, places=6)

        # Successful placement in tray with open gripper must strictly beat hovering high
        r_success = compute_primitive_reward(True, False, True, True, 0.0, 0.21, 0.01, 0.13, 0.061, 0.057, 0.8)
        self.assertGreater(r_success, r_high + 8.0)

        # Unreachable IK penalized cleanly
        self.assertEqual(
            compute_primitive_reward(False, False, False, False, 0.0, 0.2, 0.2, 0.057, 0.057, 0.057, 0.8),
            -2.0,
        )

    def test_frozen_normalization_replays_rollout_log_prob(self):
        torch.manual_seed(42)
        agent = ActorCritic(34, 6, hidden_dims=(32,))
        observations = torch.randn(4, 8, 34)
        agent.obs_norm.update(observations[0])
        with torch.no_grad():
            samples = [agent.get_action_and_value(obs) for obs in observations]
            actions = torch.stack([sample[0] for sample in samples])
            old_logp = torch.stack([sample[1] for sample in samples])
            _, replay, _, _ = agent.get_action_and_value(observations.flatten(0, 1), actions.flatten(0, 1))
        torch.testing.assert_close(replay, old_logp.flatten(), atol=1e-5, rtol=1e-5)

    def test_timeout_bootstrap_does_not_leak_reset_episode(self):
        # A timeout uses V(final_obs), then stops GAE recursion at the reset.
        rewards = torch.tensor([[1.0 + 0.9 * 2.0], [100.0]])
        adv, _ = compute_gae(rewards, torch.zeros_like(rewards), torch.ones_like(rewards),
                             torch.tensor([999.0]), gamma=0.9)
        self.assertAlmostEqual(adv[0, 0].item(), 2.8, places=5)


if __name__ == "__main__":
    unittest.main()

