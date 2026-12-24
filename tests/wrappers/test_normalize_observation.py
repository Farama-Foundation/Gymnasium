"""Test suite for NormalizeObservation wrapper."""

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces, wrappers
from gymnasium.error import InvalidBound
from gymnasium.wrappers import NormalizeObservation
from tests.testing_env import GenericTestEnv


def test_normalization(convergence_steps: int = 1000, testing_steps: int = 100):
    env = GenericTestEnv(
        observation_space=spaces.Box(
            low=np.array([0, -10, -5], dtype=np.float32),
            high=np.array([10, -5, 10], dtype=np.float32),
        )
    )
    env = wrappers.NormalizeObservation(env)

    env.reset(seed=123)
    env.observation_space.seed(123)
    env.action_space.seed(123)
    for _ in range(convergence_steps):
        env.step(env.action_space.sample())

    observations = []
    for _ in range(testing_steps):
        obs, *_ = env.step(env.action_space.sample())
        observations.append(obs)
    observations = np.array(observations)  # (100, 3)

    mean_obs = np.mean(observations, axis=0)
    var_obs = np.var(observations, axis=0)
    assert mean_obs.shape == (3,) and var_obs.shape == (3,)

    assert np.allclose(mean_obs, np.zeros(3), atol=0.15)
    assert np.allclose(var_obs, np.ones(3), atol=0.15)


def test_update_running_mean_property():
    """Tests that the property `_update_running_mean` freezes/continues the running statistics updating."""
    env = GenericTestEnv()
    wrapped_env = NormalizeObservation(env)

    # Default value is True
    assert wrapped_env.update_running_mean

    wrapped_env.reset()
    rms_var_init = wrapped_env.obs_rms.var
    rms_mean_init = wrapped_env.obs_rms.mean

    # Statistics are updated when env.step()
    wrapped_env.step(None)
    rms_var_updated = wrapped_env.obs_rms.var
    rms_mean_updated = wrapped_env.obs_rms.mean
    assert rms_var_init != rms_var_updated
    assert rms_mean_init != rms_mean_updated

    # Assure property is set
    wrapped_env.update_running_mean = False
    assert not wrapped_env.update_running_mean

    # Statistics are frozen
    wrapped_env.step(None)
    assert rms_var_updated == wrapped_env.obs_rms.var
    assert rms_mean_updated == wrapped_env.obs_rms.mean


def test_normalize_obs_with_vector():
    def thunk():
        env = gym.make("CarRacing-v3")
        env = gym.wrappers.GrayscaleObservation(env)
        env = gym.wrappers.NormalizeObservation(env)
        return env

    envs = gym.vector.SyncVectorEnv([thunk for _ in range(4)])
    obs, _ = envs.reset()


@pytest.mark.parametrize("epsilon", [0.0, -1e-8, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_epsilon_is_rejected(epsilon):
    """``epsilon`` sits under a square root; once it exceeds the variance the result is NaN.

    Left unchecked, the wrapper keeps running and silently returns NaN observations
    rather than reporting that its stability parameter cannot stabilise anything.
    """
    with pytest.raises(InvalidBound, match="`epsilon` should be strictly positive"):
        NormalizeObservation(GenericTestEnv(), epsilon=epsilon)


@pytest.mark.parametrize("epsilon", [1e-8, 1e-4, 1.0])
def test_positive_epsilon_is_accepted(epsilon):
    assert NormalizeObservation(GenericTestEnv(), epsilon=epsilon).epsilon == epsilon


@pytest.mark.parametrize(
    "kwargs, dtype", [({}, np.float32), ({"rms_dtype": np.float64}, np.float64)]
)
def test_rms_dtype(kwargs, dtype):
    """``rms_dtype`` sets the statistics' dtype, only float64 still moves after many samples."""
    env = GenericTestEnv(
        observation_space=spaces.Box(-np.inf, np.inf, (1,), np.float32),
        reset_func=lambda self, seed=None, options=None: (np.float32([100]), {}),
        step_func=lambda self, action: (np.float32([101]), 0.0, False, False, {}),
    )
    env = NormalizeObservation(env, **kwargs)
    assert env.obs_rms.mean.dtype == env.obs_rms.var.dtype == dtype

    env.reset()
    env.obs_rms.update(np.full((1_000_000, 1), 100.0, dtype=np.float32))
    prev_mean = env.obs_rms.mean.copy()
    obs, *_ = env.step(env.action_space.sample())

    assert obs.dtype == np.float32
    assert np.all(env.obs_rms.mean > prev_mean) == (dtype == np.float64)
    env.close()
