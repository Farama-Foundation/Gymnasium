"""Tests that apply to every vector action wrapper, e.g., that the caller's actions are not modified in-place."""

from __future__ import annotations

import inspect
import warnings
from copy import deepcopy
from functools import partial
from typing import Any

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.spaces import Box, Dict, Discrete
from gymnasium.utils.env_checker import data_equivalence
from gymnasium.vector import (
    AsyncVectorEnv,
    AutoresetMode,
    SyncVectorEnv,
    VectorActionWrapper,
)
from tests.testing_env import GenericTestEnv

BOX_ACTION_SPACE = Box(-1, 1, shape=(3,), dtype=np.float32)
DICT_ACTION_SPACE = Dict({"a": BOX_ACTION_SPACE, "b": Box(0, 1, shape=(2, 2))})

# The vector action wrappers with the constructor kwargs and sub-environment action space to test them with
VECTOR_ACTION_WRAPPERS: dict[str, list[tuple[dict[str, Any], gym.Space]]] = {
    "TransformAction": [
        ({"func": lambda actions: 0.5 * actions}, BOX_ACTION_SPACE),
        (
            {"func": lambda actions: {key: -value for key, value in actions.items()}},
            DICT_ACTION_SPACE,
        ),
    ],
    "VectorizeTransformAction": [
        # The same action space, previously, the transformed actions were written into the caller's actions
        (
            {
                "wrapper": gym.wrappers.TransformAction,
                "func": lambda action: 0.5 * action,
                "action_space": None,
            },
            BOX_ACTION_SPACE,
        ),
        (
            {
                "wrapper": gym.wrappers.TransformAction,
                "func": lambda action: {key: -value for key, value in action.items()},
                "action_space": None,
            },
            DICT_ACTION_SPACE,
        ),
        # A different action space
        (
            {
                "wrapper": gym.wrappers.TransformAction,
                "func": lambda action: np.tanh(action),
                "action_space": Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            },
            BOX_ACTION_SPACE,
        ),
    ],
    "ClipAction": [({}, BOX_ACTION_SPACE)],
    "RescaleAction": [({"min_action": 0.0, "max_action": 2.0}, BOX_ACTION_SPACE)],
}


def _is_vector_action_wrapper(name: str) -> bool:
    wrapper = getattr(gym.wrappers.vector, name)
    return inspect.isclass(wrapper) and issubclass(wrapper, VectorActionWrapper)


def test_all_vector_action_wrappers_are_tested():
    """Checks that every vector action wrapper is included in `VECTOR_ACTION_WRAPPERS`."""
    vector_action_wrappers = {
        name for name in gym.wrappers.vector.__all__ if _is_vector_action_wrapper(name)
    }
    assert vector_action_wrappers == set(VECTOR_ACTION_WRAPPERS)


@pytest.mark.parametrize("autoreset_mode", list(AutoresetMode))
@pytest.mark.parametrize(
    "wrapper_name, kwargs, env_action_space",
    [
        (wrapper_name, kwargs, env_action_space)
        for wrapper_name, cases in VECTOR_ACTION_WRAPPERS.items()
        for kwargs, env_action_space in cases
    ],
)
def test_actions_not_modified_in_place(
    wrapper_name: str,
    kwargs: dict[str, Any],
    env_action_space: gym.Space,
    autoreset_mode: AutoresetMode,
    num_envs: int = 3,
    num_steps: int = 20,
):
    """Checks that the vector action wrapper doesn't modify the caller's actions in-place."""
    envs = getattr(gym.wrappers.vector, wrapper_name)(
        SyncVectorEnv(
            [
                lambda: GenericTestEnv(action_space=env_action_space)
                for _ in range(num_envs)
            ],
            autoreset_mode=autoreset_mode,
        ),
        **kwargs,
    )
    envs.reset(seed=123)
    envs.action_space.seed(123)

    for _ in range(num_steps):
        actions = envs.action_space.sample()
        actions_copy = deepcopy(actions)
        envs.step(actions)
        assert data_equivalence(actions, actions_copy), (
            f"{wrapper_name} modified the actions in-place"
        )

    envs.close()


@pytest.mark.parametrize("vector_env", [SyncVectorEnv, AsyncVectorEnv])
@pytest.mark.parametrize(
    "wrapper_name, kwargs, actions",
    [
        ("ClipAction", {}, np.array([[-9, 9], [-1.5, 9], [3, -9]], dtype=np.float32)),
        (
            "RescaleAction",
            {"min_action": -1.0, "max_action": 1.0},
            np.array([[-1, 1], [0.5, 1], [0, -1]], dtype=np.float32),
        ),
    ],
)
def test_different_action_bounds(vector_env, wrapper_name, kwargs, actions):
    """Checks that the wrapper uses each sub-environment's own bounds with `action_mode="different"`."""

    def step_func(self, action):
        return self.observation_space.sample(), 0, False, False, {"action": action}

    def make_env(limit: int) -> gym.Env:
        return GenericTestEnv(
            action_space=Box(-limit, limit, shape=(2,), dtype=np.float32),
            step_func=step_func,
        )

    limits = (1, 2, 5)
    env_fns = [partial(make_env, limit) for limit in limits]
    wrapped_env_fns = [
        lambda env_fn=env_fn: getattr(gym.wrappers, wrapper_name)(env_fn(), **kwargs)
        for env_fn in env_fns
    ]
    # `VectorWrapper(VectorEnv)` should match `VectorEnv(Wrapper)`
    envs = getattr(gym.wrappers.vector, wrapper_name)(
        vector_env(env_fns, action_mode="different"), **kwargs
    )
    expected_envs = vector_env(wrapped_env_fns, action_mode="different")
    assert envs.action_space == expected_envs.action_space
    assert envs.single_action_space == expected_envs.single_action_space

    envs.reset(seed=123)
    expected_envs.reset(seed=123)
    info = envs.step(actions)[-1]
    expected_info = expected_envs.step(actions)[-1]
    np.testing.assert_allclose(
        np.stack(info["action"]), np.stack(expected_info["action"])
    )
    assert np.all(np.abs(np.stack(info["action"])).max(axis=1) <= limits)

    envs.close()
    expected_envs.close()


def test_transform_action_different_action_bounds():
    """Checks that `TransformAction` keeps the differing spaces, without warning, if no new space is given."""
    envs = SyncVectorEnv(
        [
            lambda limit=limit: GenericTestEnv(action_space=Box(-limit, limit, (2,)))
            for limit in (1, 2, 5)
        ],
        action_mode="different",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wrapped_envs = gym.wrappers.vector.TransformAction(envs, lambda x: x)
    assert wrapped_envs.action_space == envs.action_space
    wrapped_envs.close()


def test_vectorize_transform_action_different_discrete_spaces():
    """Checks that `VectorizeTransformAction` keeps the differing spaces if no new space is given."""
    envs = SyncVectorEnv(
        [lambda n=n: GenericTestEnv(action_space=Discrete(n)) for n in (2, 3, 5)],
        action_mode="different",
    )
    wrapped_envs = gym.wrappers.vector.VectorizeTransformAction(
        envs, gym.wrappers.TransformAction, func=lambda x: x, action_space=None
    )
    assert wrapped_envs.action_space == envs.action_space
    wrapped_envs.close()
