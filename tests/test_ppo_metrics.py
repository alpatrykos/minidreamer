import numpy as np

from minidreamer.baselines.train_ppo import _action_to_int, evaluate_ppo_policy
from minidreamer.config import load_config


class ConstantPolicy:
    def predict(self, obs, deterministic=True):
        return np.asarray(0), None


def test_action_to_int_accepts_scalar_and_array_actions():
    assert _action_to_int(2) == 2
    assert _action_to_int(np.asarray([3])) == 3


def test_evaluate_ppo_policy_reports_episode_metrics():
    config = load_config("configs/fourrooms_ppo.yaml")
    metrics = evaluate_ppo_policy(ConstantPolicy(), config, episodes=1, seed=0)

    assert set(metrics) == {
        "mean_return",
        "median_return",
        "std_return",
        "mean_episode_length",
        "success_rate",
    }
    assert metrics["mean_episode_length"] > 0
    assert 0.0 <= metrics["success_rate"] <= 1.0
