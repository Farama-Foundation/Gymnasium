"""Test suite for ResizeObservation wrapper."""

from __future__ import annotations

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.spaces import Box
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation
from tests.testing_env import GenericTestEnv
from tests.wrappers.utils import (
    check_obs,
    record_random_obs_reset,
    record_random_obs_step,
)


@pytest.mark.parametrize(
    "env",
    (
        GenericTestEnv(
            observation_space=Box(0, 255, shape=(60, 60, 3), dtype=np.uint8),
            reset_func=record_random_obs_reset,
            step_func=record_random_obs_step,
        ),
        GenericTestEnv(
            observation_space=Box(0, 255, shape=(60, 60), dtype=np.uint8),
            reset_func=record_random_obs_reset,
            step_func=record_random_obs_step,
        ),
        GenericTestEnv(
            observation_space=Box(0, 255, shape=(60, 60, 1), dtype=np.uint8),
            reset_func=record_random_obs_reset,
            step_func=record_random_obs_step,
        ),
    ),
)
def test_resize_observation_wrapper(env):
    """Test the ``ResizeObservation`` that the observation has changed size."""

    wrapped_env = ResizeObservation(env, (25, 25))
    assert isinstance(wrapped_env.observation_space, Box)
    assert wrapped_env.observation_space.shape[:2] == (25, 25)

    obs, info = wrapped_env.reset()
    check_obs(env, wrapped_env, obs, info["obs"])

    obs, _, _, _, info = wrapped_env.step(None)
    check_obs(env, wrapped_env, obs, info["obs"])


@pytest.mark.parametrize("keep_dim", (False, True))
@pytest.mark.parametrize("shape", ((3, 4), (1, 1)))
def test_resize_grayscale_observation(keep_dim, shape):
    """Resizing preserves the grayscale wrapper's choice of channel dimension."""
    env = GenericTestEnv(
        observation_space=Box(0, 255, shape=(6, 8, 3), dtype=np.uint8),
        reset_func=record_random_obs_reset,
        step_func=record_random_obs_step,
    )
    wrapped_env = ResizeObservation(GrayscaleObservation(env, keep_dim=keep_dim), shape)
    expected_shape = shape + ((1,) if keep_dim else ())
    assert wrapped_env.observation_space.shape == expected_shape

    obs, _ = wrapped_env.reset()
    assert obs.shape == expected_shape
    assert obs.dtype == np.uint8
    assert obs in wrapped_env.observation_space

    obs, _, _, _, _ = wrapped_env.step(None)
    assert obs.shape == expected_shape
    assert obs.dtype == np.uint8
    assert obs in wrapped_env.observation_space


@pytest.mark.parametrize("shape", ((10, 10), (20, 20), (60, 60), (100, 100)))
def test_resize_shapes(shape: tuple[int, int]):
    env = ResizeObservation(gym.make("CarRacing-v3"), shape)
    assert env.observation_space == Box(
        low=0, high=255, shape=shape + (3,), dtype=np.uint8
    )

    obs, _info = env.reset()
    assert obs in env.observation_space
    obs, _, _, _, _ = env.step(env.action_space.sample())
    assert obs in env.observation_space


def test_invalid_input():
    env = gym.make("CarRacing-v3")

    with pytest.raises(ValueError):
        ResizeObservation(env, ())
    with pytest.raises(ValueError):
        ResizeObservation(env, (1,))
    with pytest.raises(ValueError):
        ResizeObservation(env, (1, 1, 1, 1))
    with pytest.raises(ValueError):
        ResizeObservation(env, (-1, 1))
    with pytest.raises(ValueError):
        ResizeObservation(gym.make("CartPole-v1"), (1, 1))
    with pytest.raises(TypeError):
        ResizeObservation(gym.make("Blackjack-v1"), (1, 1))
