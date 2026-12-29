"""Test suite for vector AddRenderObservation wrapper."""

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.spaces import Box, Dict
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from gymnasium.wrappers.vector import AddRenderObservation
from tests.testing_env import GenericTestEnv


@pytest.mark.parametrize("vectorization_mode", ("vector_entry_point", "sync", "async"))
@pytest.mark.parametrize("render_only", (True, False))
def test_observations_match_render(vectorization_mode, render_only):
    """Checks the observations contain the current frame of each sub-environment, including after they are autoreset."""
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=3,
        vectorization_mode=vectorization_mode,
        render_mode="rgb_array",
    )
    envs = AddRenderObservation(envs, render_only=render_only)

    obs, _ = envs.reset(seed=123)
    envs.action_space.seed(123)
    num_episodes = 0
    for _ in range(40):
        assert obs in envs.observation_space
        frames = obs if render_only else obs["pixels"]
        assert np.array_equal(frames, np.stack(envs.render()))
        frames_copy = frames.copy()

        obs, _, terminations, _, _ = envs.step(envs.action_space.sample())
        # Previously returned frames must not be overwritten
        assert np.array_equal(frames, frames_copy)
        num_episodes += np.sum(terminations)

    assert num_episodes > 0
    envs.close()


def make_env(render_mode="rgb_array", render_func=lambda self: np.zeros((4, 5, 3))):
    """Makes an environment with a dictionary observation that renders with ``render_func``."""
    return GenericTestEnv(
        observation_space=Dict(state=Box(-1, 1, (2,))),
        render_mode=render_mode,
        render_func=render_func,
    )


@pytest.mark.parametrize("render_mode", (None, "human"))
def test_invalid_render_mode(render_mode):
    """Checks that render modes that don't return a frame are rejected."""
    envs = SyncVectorEnv([lambda: make_env(render_mode=render_mode)])
    with pytest.raises(ValueError, match="requires render_mode to be not None"):
        AddRenderObservation(envs)


def test_non_array_render():
    """Checks that environments that don't render as an array are rejected, e.g., for ``rgb_array_list``."""
    envs = SyncVectorEnv([lambda: make_env(render_func=lambda self: [])])
    with pytest.raises(TypeError, match="to return a numpy array"):
        AddRenderObservation(envs)


def test_conflicting_keys():
    """Checks that the frames can't silently replace the original observations."""
    envs = SyncVectorEnv([make_env])
    with pytest.raises(ValueError, match="already exists in the observation space"):
        AddRenderObservation(envs, render_only=False, render_key="state")

    envs = gym.make_vec("CartPole-v1", num_envs=2, render_mode="rgb_array")
    with pytest.raises(ValueError, match="render_key and obs_key must be different"):
        AddRenderObservation(envs, render_only=False, render_key="a", obs_key="a")


def test_same_step_autoreset():
    """Checks that same-step autoreset is rejected, as the final frame can't be rendered after the reset."""
    envs = SyncVectorEnv([make_env], autoreset_mode=AutoresetMode.SAME_STEP)
    with pytest.raises(ValueError, match="Expected autoreset_mode to be"):
        AddRenderObservation(envs)
