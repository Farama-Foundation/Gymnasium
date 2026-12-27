import re
from functools import partial

import numpy as np
import pytest

from gymnasium.spaces import Box, Dict, Discrete, MultiDiscrete, Tuple
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from gymnasium.vector.utils import batch_differing_spaces, iterate
from tests.testing_env import GenericTestEnv


def step_with_action_in_info(self, action):
    """Checks the action is within this environment's action space and returns it in ``info``."""
    assert action in self.action_space, f"{action} not in {self.action_space}"
    return self.observation_space.sample(), 0, False, False, {"action": action}


def create_env(action_space):
    return lambda: GenericTestEnv(
        action_space=action_space, step_func=step_with_action_in_info
    )


# Test cases for both SyncVectorEnv and AsyncVectorEnv
@pytest.mark.parametrize(
    "vector_env_fn",
    [SyncVectorEnv, AsyncVectorEnv, partial(AsyncVectorEnv, shared_memory=False)],
    ids=[
        "SyncVectorEnv",
        "AsyncVectorEnv(shared_memory=True)",
        "AsyncVectorEnv(shared_memory=False)",
    ],
)
class TestVectorEnvActionModes:
    def test_invalid_action_mode(self, vector_env_fn):
        with pytest.raises(
            ValueError,
            match=re.escape(
                "Invalid `action_mode`, expected: 'same' or 'different', actual got invalid"
            ),
        ):
            vector_env_fn([create_env(Discrete(2))], action_mode="invalid")

    @pytest.mark.parametrize("kwargs", [{}, {"action_mode": "same"}])
    def test_same_with_different_spaces(self, vector_env_fn, kwargs):
        spaces = [Box(low=-i, high=i, shape=(2,)) for i in range(1, 4)]
        with pytest.raises(
            RuntimeError,
            match=r"sub-environments action spaces are not equivalent.*If this is intentional, use `action_mode='different'` instead.",
        ):
            vector_env_fn([create_env(space) for space in spaces], **kwargs)

    @pytest.mark.parametrize(
        "spaces",
        [
            [Box(low=-i, high=i, shape=(2,)) for i in range(1, 4)],
            [Discrete(n) for n in range(2, 5)],
            [MultiDiscrete([n, n + 1]) for n in range(2, 5)],
            [
                Dict({"a": Discrete(n), "b": Box(low=0, high=n, shape=(2,))})
                for n in range(2, 5)
            ],
            [Tuple((Discrete(n), Box(low=0, high=n, shape=(2,)))) for n in range(2, 5)],
        ],
        ids=["Box", "Discrete", "MultiDiscrete", "Dict", "Tuple"],
    )
    def test_different_with_different_spaces(self, vector_env_fn, spaces):
        envs = vector_env_fn(
            [create_env(space) for space in spaces], action_mode="different"
        )
        assert envs.action_space == batch_differing_spaces(spaces)
        assert envs.single_action_space == spaces[0]

        envs.reset(seed=123)
        envs.action_space.seed(123)
        for _ in range(20):
            # `step_with_action_in_info` checks that each action is in its sub-environment's space
            envs.step(envs.action_space.sample())
        envs.close()

    def test_each_env_gets_its_own_action(self, vector_env_fn):
        spaces = [Box(low=-i, high=i, shape=(2,)) for i in (1, 2, 5)]
        envs = vector_env_fn(
            [create_env(space) for space in spaces], action_mode="different"
        )
        envs.reset(seed=123)
        actions = envs.action_space.high
        _, _, _, _, info = envs.step(actions)
        for expected, actual in zip(
            iterate(envs.action_space, actions), info["action"], strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
        envs.close()

    def test_different_with_same_spaces(self, vector_env_fn):
        env_fns = [create_env(Box(low=-1, high=1, shape=(2,))) for _ in range(3)]
        same_envs = vector_env_fn(env_fns, action_mode="same")
        different_envs = vector_env_fn(env_fns, action_mode="different")
        assert different_envs.action_space == same_envs.action_space
        assert different_envs.single_action_space == same_envs.single_action_space
        same_envs.close()
        different_envs.close()

    @pytest.mark.parametrize(
        "spaces",
        [
            [Box(low=0, high=1, shape=(i + 1,)) for i in range(3)],
            [
                Box(low=0, high=1, shape=(2,), dtype=dtype)
                for dtype in (np.float32, np.float64)
            ],
            [Box(low=0, high=1, shape=(3,)), Discrete(5)],
        ],
        ids=["shape", "dtype", "type"],
    )
    def test_different_with_incompatible_spaces(self, vector_env_fn, spaces):
        with pytest.raises(
            RuntimeError,
            match="action spaces do not share a common shape and dtype",
        ):
            vector_env_fn(
                [create_env(space) for space in spaces], action_mode="different"
            )
