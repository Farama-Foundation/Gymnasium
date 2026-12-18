"""Tests for enforcing reset order before dispatching vector calls."""

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from tests.testing_env import GenericTestEnv
from tests.wrappers.vector.utils import check_vector_wrapper_equivalence


@pytest.mark.parametrize("mode", list(AutoresetMode))
@pytest.mark.parametrize("backend", ["sync", "async"])
def test_order_enforcing(mode, backend):
    """Rejected calls must leave the workers usable for the initial reset."""
    envs = gym.wrappers.vector.OrderEnforcing(
        gym.make_vec(
            "FrozenLake-v1",
            num_envs=2,
            vectorization_mode=backend,
            render_mode="ansi",
            vector_kwargs={"autoreset_mode": mode},
        )
    )
    assert not envs.has_reset
    with pytest.raises(gym.error.ResetNeeded):
        envs.step(envs.action_space.sample())
    with pytest.raises(gym.error.ResetNeeded):
        envs.render()
    envs.reset(seed=42)
    assert envs.has_reset
    envs.step(envs.action_space.sample())
    assert len(envs.render()) == 2
    envs.close()


def test_render_before_reset():
    """Disabling the render check does not disable the step check."""
    envs = gym.wrappers.vector.OrderEnforcing(
        SyncVectorEnv([GenericTestEnv]), disable_render_order_enforcing=True
    )
    assert envs.render() == (None,)
    with pytest.raises(gym.error.ResetNeeded):
        envs.step(envs.action_space.sample())
    envs.close()


@pytest.mark.parametrize("mode", list(AutoresetMode))
def test_equivalence(mode):
    """Check normal operation across staggered episode boundaries."""
    check_vector_wrapper_equivalence(
        mode,
        3,
        "CartPole-v1",
        gym.wrappers.vector.OrderEnforcing,
        {},
        gym.wrappers.OrderEnforcing,
        {},
    )


def test_partial_initial_reset():
    """A masked reset does not initialize the other workers."""
    envs = gym.wrappers.vector.OrderEnforcing(
        gym.make_vec("CartPole-v1", num_envs=2, vectorization_mode="async")
    )
    envs.reset(options={"reset_mask": np.array([True, False])})
    assert not envs.has_reset
    with pytest.raises(gym.error.ResetNeeded):
        envs.step(envs.action_space.sample())
    envs.reset(options={"reset_mask": np.array([False, True])})
    assert envs.has_reset
    envs.step(envs.action_space.sample())
    envs.close()
