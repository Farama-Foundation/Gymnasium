"""Test the vector environment information."""

from __future__ import annotations

from functools import partial
from typing import Any, SupportsFloat

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Box, Discrete
from gymnasium.utils.env_checker import data_equivalence
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv, VectorEnv
from gymnasium.vector.async_vector_env import AsyncState


def test_vector_add_info():
    env = VectorEnv()

    # Test num-envs==1 then expand_dims(sub-env-info) == vector-infos
    env.num_envs = 1
    sub_env_info = {"a": 0, "b": 0.0, "c": None, "d": np.zeros((2,)), "e": Discrete(1)}
    vector_infos = env._add_info({}, sub_env_info, 0)
    expected_vector_infos = {
        "a": np.array([0]),
        "b": np.array([0.0]),
        "c": np.array([None], dtype=object),
        "d": np.zeros(
            (
                1,
                2,
            )
        ),
        "e": np.array([Discrete(1)], dtype=object),
        "_a": np.array([True]),
        "_b": np.array([True]),
        "_c": np.array([True]),
        "_d": np.array([True]),
        "_e": np.array([True]),
    }
    assert data_equivalence(vector_infos, expected_vector_infos)

    # Thought: num-envs>1 then vector-infos should have the same structure as sub-env-info
    env.num_envs = 3
    sub_env_infos = [
        {"a": 0, "b": 0.0, "c": None, "d": np.zeros((2,)), "e": Discrete(1)},
        {"a": 1, "b": 1.0, "c": None, "d": np.zeros((2,)), "e": Discrete(2)},
        {"a": 2, "b": 2.0, "c": None, "d": np.zeros((2,)), "e": Discrete(3)},
    ]

    vector_infos = {}
    for i, info in enumerate(sub_env_infos):
        vector_infos = env._add_info(vector_infos, info, i)

    expected_vector_infos = {
        "a": np.array([0, 1, 2]),
        "b": np.array([0.0, 1.0, 2.0]),
        "c": np.array([None, None, None], dtype=object),
        "d": np.zeros((3, 2)),
        "e": np.array([Discrete(1), Discrete(2), Discrete(3)], dtype=object),
        "_a": np.array([True, True, True]),
        "_b": np.array([True, True, True]),
        "_c": np.array([True, True, True]),
        "_d": np.array([True, True, True]),
        "_e": np.array([True, True, True]),
    }
    assert data_equivalence(vector_infos, expected_vector_infos)

    # Test different structures of sub-infos
    env.num_envs = 3
    sub_env_infos = [
        {"a": 1, "b": 1.0},
        {"c": None, "d": np.zeros((2,))},
        {"e": Discrete(3)},
    ]

    vector_infos = {}
    for i, info in enumerate(sub_env_infos):
        vector_infos = env._add_info(vector_infos, info, i)

    expected_vector_infos = {
        "a": np.array([1, 0, 0]),
        "b": np.array([1.0, 0.0, 0.0]),
        "c": np.array([None, None, None], dtype=object),
        "d": np.zeros((3, 2)),
        "e": np.array([None, None, Discrete(3)], dtype=object),
        "_a": np.array([True, False, False]),
        "_b": np.array([True, False, False]),
        "_c": np.array([False, True, False]),
        "_d": np.array([False, True, False]),
        "_e": np.array([False, False, True]),
    }
    assert data_equivalence(vector_infos, expected_vector_infos)

    # Test recursive structure
    env.num_envs = 3
    sub_env_infos = [
        {"episode": {"a": 1, "b": 1.0}},
        {"episode": {"a": 2, "b": 2.0}, "a": 1},
        {"a": 2},
    ]

    vector_infos = {}
    for i, info in enumerate(sub_env_infos):
        vector_infos = env._add_info(vector_infos, info, i)

    expected_vector_infos = {
        "episode": {
            "a": np.array([1, 2, 0]),
            "b": np.array([1.0, 2.0, 0.0]),
            "_a": np.array([True, True, False]),
            "_b": np.array([True, True, False]),
        },
        "_episode": np.array([True, True, False]),
        "a": np.array([0, 1, 2]),
        "_a": np.array([False, True, True]),
    }
    assert data_equivalence(vector_infos, expected_vector_infos)


@pytest.mark.parametrize(
    "values",
    [
        # dtype mismatches that would otherwise be silently cast
        (0, 0.5),
        (False, 0.5),
        (np.True_, 0.5),
        (np.int32(0), np.float32(0.5)),
        (np.float32(0.5), 0.5),
        (np.array([0, 1]), np.array([0.5, 1.5])),
        (np.array([False, True]), np.array([0.5, 1.5])),
        # shape mismatches that would otherwise be silently broadcast or raise an unclear error
        (np.zeros(3), 1.0),
        (np.zeros(3), np.ones(1)),
        (np.zeros(3), np.zeros(2)),
        (np.zeros((2, 3)), np.zeros((3, 2))),
        # numeric value then an unknown object
        (0.5, None),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_vector_add_info_mismatched_dtype_or_shape(values, reverse, nested):
    """Sub-environment infos with a different dtype or shape for the same key raise an error in either order."""
    if reverse:
        values = values[::-1]
    if values[0] is None:
        pytest.skip("Unknown objects are batched into an object array without checks")

    env = VectorEnv()
    env.num_envs = len(values)

    vector_infos = env._add_info(
        {}, {"episode": {"metric": values[0]}} if nested else {"metric": values[0]}, 0
    )
    with pytest.raises(ValueError, match="'metric'"):
        env._add_info(
            vector_infos,
            {"episode": {"metric": values[1]}} if nested else {"metric": values[1]},
            1,
        )


@pytest.mark.parametrize("values", [(True, np.False_), (np.True_, np.False_)])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_vector_add_info_python_and_numpy_bool(values, reverse, nested):
    """Python and NumPy bools for the same key are batched into a bool array in either order."""
    if reverse:
        values = values[::-1]

    env = VectorEnv()
    env.num_envs = 3

    vector_infos = {}
    for i, value in enumerate(values):
        info = {"episode": {"metric": value}} if nested else {"metric": value}
        vector_infos = env._add_info(vector_infos, info, i)

    if nested:
        vector_infos = vector_infos["episode"]
    expected_vector_infos = {
        "metric": np.array([*values, False], dtype=bool),
        "_metric": np.array([True, True, False]),
    }
    assert data_equivalence(vector_infos, expected_vector_infos)


def test_vector_add_info_object_array_accepts_any_value():
    """An info key whose first value is an unknown object is batched into an object array of any values."""
    env = VectorEnv()
    env.num_envs = 3

    vector_infos = {}
    for i, value in enumerate([None, 0.5, np.zeros(2)]):
        vector_infos = env._add_info(vector_infos, {"metric": value}, i)

    assert vector_infos["metric"].dtype == object
    assert vector_infos["metric"][0] is None
    assert vector_infos["metric"][1] == 0.5
    assert np.array_equal(vector_infos["metric"][2], np.zeros(2))


class ReturnInfoEnv(gym.Env):
    def __init__(self, infos):
        self.observation_space = Box(0, 1)
        self.action_space = Box(0, 1)

        self.infos = infos

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        return self.observation_space.sample(), self.infos[0]

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        return self.observation_space.sample(), 0, True, False, self.infos[1]


@pytest.mark.parametrize("vectorizer", [AsyncVectorEnv, SyncVectorEnv])
def test_vector_return_info(vectorizer):
    vec_env = vectorizer(
        [
            lambda: ReturnInfoEnv([{"a": 1}, {"c": np.array([1, 2])}]),
            lambda: ReturnInfoEnv([{"a": 2, "b": 3}, {"c": np.array([3, 4])}]),
        ]
    )

    reset_expected_infos = {
        "a": np.array([1, 2]),
        "b": np.array([0, 3]),
        "_a": np.array([True, True]),
        "_b": np.array([False, True]),
    }
    step_expected_infos = {
        "c": np.array([[1, 2], [3, 4]]),
        "_c": np.array([True, True]),
    }

    _, reset_info = vec_env.reset()
    assert data_equivalence(reset_info, reset_expected_infos)
    _, _, _, _, step_info = vec_env.step(vec_env.action_space.sample())
    assert data_equivalence(step_info, step_expected_infos)


@pytest.mark.parametrize(
    "values",
    [
        ({"a": 1}, 1),
        ({"a": 1}, 0.5),
        ({"a": 1}, np.array([1, 2])),
        ({"a": 1}, None),
        ({"a": 1}, "text"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_vector_add_info_mismatched_dict_and_non_dict(values, reverse, nested):
    """Mixing dict and non-dict info values for the same key raises a ValueError in either order."""
    if reverse:
        values = values[::-1]

    env = VectorEnv()
    env.num_envs = len(values)

    def make_info(val):
        if nested:
            return {"outer": {"inner": val}}
        return {"metric": val}

    expected_key = "'inner'" if nested else "'metric'"
    vector_infos = env._add_info({}, make_info(values[0]), 0)
    with pytest.raises(ValueError, match=expected_key):
        env._add_info(vector_infos, make_info(values[1]), 1)


@pytest.mark.parametrize("vectorizer", [AsyncVectorEnv, SyncVectorEnv])
@pytest.mark.parametrize("reverse", [False, True])
def test_vector_env_mismatched_dict_and_non_dict_info(vectorizer, reverse):
    """Sub-environments mixing dict and scalar info values raise a ValueError in vectorized envs."""
    values = ({"score": 1}, 2) if not reverse else (2, {"score": 1})
    vec_env = vectorizer(
        [
            lambda val=values[0]: ReturnInfoEnv(({"metric": val}, {"metric": val})),
            lambda val=values[1]: ReturnInfoEnv(({"metric": val}, {"metric": val})),
        ]
    )
    try:
        with pytest.raises(ValueError, match="'metric'"):
            vec_env.reset()
    finally:
        vec_env.close()


class DifferentInfoKeysEnv(gym.Env):
    """Environment where ``reset`` and ``step`` share an info key and each return keys that the other doesn't."""

    observation_space = Box(0, 10)
    action_space = Discrete(2)

    def __init__(self, episode_length: int):
        self.episode_length = episode_length

    def _get_obs(self):
        return np.array([self.timestep], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        """Resets the environment."""
        super().reset(seed=seed)
        self.timestep = 0
        info = {"time": 0, "start": np.ones(2), "agent": {"hp": 10}}
        return self._get_obs(), info

    def step(self, action):
        """Steps through the environment, terminating after ``episode_length`` steps."""
        self.timestep += 1
        info = {
            "time": self.timestep,
            "velocity": np.full(3, 0.5),
            "agent": {"hp": 10 - self.timestep, "damage": 1.0},
        }
        terminated = self.timestep >= self.episode_length
        return self._get_obs(), 0.0, terminated, False, info


@pytest.mark.parametrize("vectorizer", [AsyncVectorEnv, SyncVectorEnv])
@pytest.mark.parametrize(
    "autoreset_mode", [AutoresetMode.NEXT_STEP, AutoresetMode.SAME_STEP]
)
def test_autoreset_with_different_reset_and_step_info_keys(vectorizer, autoreset_mode):
    """Keys missing from a resetting or stepping sub-environment are masked when batched together."""
    envs = vectorizer(
        [partial(DifferentInfoKeysEnv, episode_length) for episode_length in (1, 3)],
        autoreset_mode=autoreset_mode,
    )
    actions = np.zeros(2, dtype=np.int64)

    envs.reset()
    _, _, terminations, _, infos = envs.step(actions)
    assert np.array_equal(terminations, [True, False])

    # The first sub-environment resets while the second steps
    if autoreset_mode == AutoresetMode.NEXT_STEP:
        _, _, _, _, infos = envs.step(actions)
        timestep = 2
    else:
        timestep = 1

        # The terminating step's info is within `final_info`
        assert np.array_equal(infos.pop("_final_obs"), [True, False])
        assert data_equivalence(
            infos.pop("final_obs"),
            np.array([np.array([1], dtype=np.float32), None], dtype=object),
        )
        assert np.array_equal(infos.pop("_final_info"), [True, False])
        assert data_equivalence(
            infos.pop("final_info"),
            {
                "time": np.array([1, 0]),
                "_time": np.array([True, False]),
                "velocity": np.array([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]),
                "_velocity": np.array([True, False]),
                "agent": {
                    "hp": np.array([9, 0]),
                    "_hp": np.array([True, False]),
                    "damage": np.array([1.0, 0.0]),
                    "_damage": np.array([True, False]),
                },
                "_agent": np.array([True, False]),
            },
        )

    assert data_equivalence(
        infos,
        {
            "time": np.array([0, timestep]),
            "_time": np.array([True, True]),
            "start": np.array([[1.0, 1.0], [0.0, 0.0]]),
            "_start": np.array([True, False]),
            "velocity": np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
            "_velocity": np.array([False, True]),
            "agent": {
                "hp": np.array([10, 10 - timestep]),
                "_hp": np.array([True, True]),
                "damage": np.array([0.0, 1.0]),
                "_damage": np.array([False, True]),
            },
            "_agent": np.array([True, True]),
        },
    )
    envs.close()


class MetricInfoEnv(gym.Env):
    """Environment that returns ``metric`` in the info of ``info_method`` and ``0`` otherwise."""

    observation_space = Box(0, 1)
    action_space = Discrete(2)

    def __init__(self, metric: float, info_method: str):
        self.metric = metric
        self.info_method = info_method

    def reset(self, *, seed=None, options=None):
        """Resets the environment."""
        super().reset(seed=seed)
        metric = self.metric if self.info_method == "reset" else 0
        return np.zeros(1, dtype=np.float32), {"metric": metric}

    def step(self, action):
        """Steps through the environment."""
        metric = self.metric if self.info_method == "step" else 0
        return np.zeros(1, dtype=np.float32), 0.0, False, False, {"metric": metric}


@pytest.mark.parametrize("info_method", ["reset", "step"])
@pytest.mark.parametrize("shared_memory", [False, True])
def test_async_vector_env_usable_after_mismatched_info(info_method, shared_memory):
    """A mismatched info error leaves no pending call or unread worker results."""
    # The mismatch is in the middle sub-environment so that results still follow it
    metrics = (0, 0.5, 0)
    envs = AsyncVectorEnv(
        [partial(MetricInfoEnv, metric, info_method) for metric in metrics],
        shared_memory=shared_memory,
    )
    try:
        if info_method == "step":
            envs.reset()

        with pytest.raises(ValueError, match="'metric'"):
            if info_method == "reset":
                envs.reset()
            else:
                envs.step(np.zeros(3, dtype=np.int64))

        assert envs._state == AsyncState.DEFAULT
        envs.call_async("metric")
        assert envs.call_wait(timeout=5) == metrics
    finally:
        # Terminate as a normal close would wait on any call left pending
        envs.close(terminate=True)
