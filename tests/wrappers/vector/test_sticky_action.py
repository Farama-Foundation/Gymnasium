"""Test suite for vector StickyAction wrapper."""

from __future__ import annotations

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import wrappers
from gymnasium.error import InvalidBound, InvalidProbability
from gymnasium.spaces import Box, Dict, Discrete
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from tests.testing_env import GenericTestEnv
from tests.wrappers.utils import record_action_as_obs_step
from tests.wrappers.vector.utils import check_vector_wrapper_equivalence

SPACES = {
    "discrete": Discrete(100),
    "box": Box(-1, 1, shape=(3,), dtype=np.float32),
    "dict": Dict({"a": Discrete(100), "b": Box(-1, 1, shape=(2,), dtype=np.float32)}),
}


def make_record_action_env(space: gym.Space) -> gym.Env:
    """Makes an environment that returns the executed action as the observation and doesn't use its `np_random`."""
    return GenericTestEnv(
        action_space=space,
        observation_space=space,
        step_func=record_action_as_obs_step,
    )


@pytest.fixture
def record_action_env_ids():
    env_ids = {name: f"RecordAction-{name}-v0" for name in SPACES}
    for name, env_id in env_ids.items():
        gym.register(
            env_id, lambda space=SPACES[name]: make_record_action_env(space=space)
        )

    yield env_ids

    for env_id in env_ids.values():
        del gym.registry[env_id]


@pytest.mark.parametrize("autoreset_mode", list(AutoresetMode))
@pytest.mark.parametrize("num_envs", (1, 3))
@pytest.mark.parametrize("space_name", list(SPACES))
@pytest.mark.parametrize("repeat_action_duration", (1, 3, (1, 4)))
def test_equivalence(
    autoreset_mode, num_envs, space_name, repeat_action_duration, record_action_env_ids
):
    """Checks that the executed actions match applying the wrapper to each sub-environment.

    The random sources only match as the sub-environments don't use their `np_random`.
    """
    kwargs = {
        "repeat_action_probability": 0.4,
        "repeat_action_duration": repeat_action_duration,
    }
    check_vector_wrapper_equivalence(
        autoreset_mode,
        num_envs,
        record_action_env_ids[space_name],
        wrappers.vector.StickyAction,
        kwargs,
        wrappers.StickyAction,
        kwargs,
    )


def make_envs(num_envs: int = 3, **kwargs) -> wrappers.vector.StickyAction:
    return wrappers.vector.StickyAction(
        SyncVectorEnv(
            [lambda: make_record_action_env(SPACES["discrete"])] * num_envs,
        ),
        **kwargs,
    )


def rollout(envs: gym.vector.VectorEnv, num_steps: int = 50) -> np.ndarray:
    """Steps with a different action on every step, returning the executed actions."""
    return np.array(
        [envs.step(np.full(envs.num_envs, i))[0].copy() for i in range(num_steps)]
    )


@pytest.mark.parametrize("seed", (123, [5, 6, 7]))
def test_seeding(seed):
    """Checks that seeding makes the repeats reproducible and that sub-environments repeat independently."""
    envs = make_envs(repeat_action_probability=0.5)

    envs.reset(seed=seed)
    actions = rollout(envs)
    envs.reset()  # without a seed, the random sources aren't restarted
    next_actions = rollout(envs)
    envs.reset(seed=seed)
    np.testing.assert_array_equal(actions, rollout(envs))

    assert not np.array_equal(actions, next_actions)
    assert not np.array_equal(actions[:, 0], actions[:, 1])


def test_reused_action_array():
    """Checks that the repeated action is the executed one when the caller reuses its action array."""
    envs = make_envs(repeat_action_probability=0.5)
    envs.reset(seed=123)
    expected_actions = rollout(envs)

    envs.reset(seed=123)
    actions = np.zeros(envs.num_envs, dtype=np.int64)
    for i, expected in enumerate(expected_actions):
        actions[:] = i
        np.testing.assert_array_equal(envs.step(actions)[0], expected)


@pytest.mark.parametrize("vectorization_mode", ("sync", "async", "vector_entry_point"))
def test_vectorization_modes(vectorization_mode):
    """Checks that the wrapper works with every type of vector environment."""
    envs = gym.make_vec(
        "CartPole-v1", num_envs=3, vectorization_mode=vectorization_mode
    )
    envs = wrappers.vector.StickyAction(envs, repeat_action_probability=0.25)
    envs.reset(seed=123)
    envs.action_space.seed(123)
    for _ in range(50):
        obs, *_ = envs.step(envs.action_space.sample())
        assert obs in envs.observation_space
    envs.close()


@pytest.mark.parametrize("repeat_action_probability", [-1, 1, 1.5])
def test_invalid_probability(repeat_action_probability):
    """Tests the probabilities that should raise an error."""
    with pytest.raises(InvalidProbability):
        make_envs(repeat_action_probability=repeat_action_probability)


@pytest.mark.parametrize("repeat_action_duration", [-4, 0, (0, 0), (4, 2), [1, 2]])
def test_invalid_duration(repeat_action_duration):
    """Tests the durations that should raise an error."""
    with pytest.raises((ValueError, InvalidBound)):
        make_envs(
            repeat_action_probability=0.5,
            repeat_action_duration=repeat_action_duration,
        )
