import numpy as np

from minidreamer.config import load_config
from minidreamer.envs.make_env import make_env, make_env_from_config


def test_make_env_returns_normalized_rgb_observation():
    env = make_env(seed=0)
    obs, _ = env.reset()
    assert obs.shape == (64, 64, 3)
    assert obs.dtype == np.float32
    assert 0.0 <= float(obs.min()) <= float(obs.max()) <= 1.0

    next_obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    assert next_obs.shape == (64, 64, 3)
    assert isinstance(float(reward), float)
    assert isinstance(bool(terminated), bool)
    assert isinstance(bool(truncated), bool)
    env.close()


def test_make_env_can_expose_restricted_action_space():
    env = make_env(seed=0, action_names=("left", "right", "forward"))
    obs, _ = env.reset()
    assert env.action_space.n == 3
    next_obs, _, _, _, _ = env.step(2)
    assert obs.shape == (64, 64, 3)
    assert next_obs.shape == (64, 64, 3)
    env.close()


def test_restricted_action_config_builds_three_action_env():
    config = load_config("configs/ablations/fourrooms_restricted_actions.yaml")
    env = make_env_from_config(config, seed=0)
    assert env.action_space.n == 3
    env.close()


def test_empty_curriculum_config_builds_env():
    config = load_config("configs/curriculum/empty_8x8_restricted_actions.yaml")
    env = make_env_from_config(config, seed=0)
    obs, _ = env.reset()
    assert env.action_space.n == 3
    assert obs.shape == (64, 64, 3)
    env.close()
