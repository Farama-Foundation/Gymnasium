"""Tests that the `env_checker` runs as expects and all errors are possible."""

import re
import sys
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces
from gymnasium.core import ObsType
from gymnasium.utils.env_checker import (
    check_env,
    check_reset_options,
    check_reset_return_info_deprecation,
    check_reset_return_type,
    check_reset_seed_determinism,
    check_reset_step_info_types,
    check_returned_data_not_reused,
    check_seed_deprecation,
    check_step_determinism,
    data_shares_objects,
)
from tests.testing_env import GenericTestEnv

CHECK_ENV_IGNORE_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is infinity. This is probably too high.",
        "For Box action spaces, we recommend using a symmetric and normalized space (range=[-1, 1] or [0, 1]). See https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html for more information.",
    ]
]


def _no_error_warnings_envs():
    yield gym.make("CartPole-v1", disable_env_checker=True).unwrapped
    yield gym.make("MountainCar-v0", disable_env_checker=True).unwrapped
    space_a = spaces.Discrete(10)
    space_b = spaces.Box(np.zeros(2, np.float32), np.ones(2, np.float32))
    yield GenericTestEnv(observation_space=spaces.Dict(a=space_a, b=space_b))
    yield GenericTestEnv(observation_space=spaces.Tuple([space_a, space_b]))
    yield GenericTestEnv(
        observation_space=spaces.Dict(a=spaces.Tuple([space_a, space_b]), b=space_b)
    )
    # NumPy comparisons return `np.bool_` termination and truncation signals
    yield GenericTestEnv(
        step_func=lambda self, action: (
            self.observation_space.sample(),
            0,
            np.False_,
            np.False_,
            {},
        )
    )


@pytest.mark.parametrize("env", _no_error_warnings_envs())
def test_no_error_warnings(env):
    """A full version of this test with all gymnasium envs is run in tests/envs/test_envs.py."""
    with warnings.catch_warnings(record=True) as caught_warnings:
        check_env(env)
    caught_warnings = [
        warning
        for warning in caught_warnings
        if str(warning.message) not in CHECK_ENV_IGNORE_WARNINGS
    ]

    assert len(caught_warnings) == 0, [warning.message for warning in caught_warnings]


def _no_super_reset(self, seed=None, options=None):
    self.np_random.random()  # generates a new prng
    # generate seed deterministic result
    self.observation_space.seed(0)
    return self.observation_space.sample(), {}


def _super_reset_fixed(self, seed=None, options=None):
    # Call super that ignores the seed passed, use fixed seed
    super(GenericTestEnv, self).reset(seed=1)
    # deterministic output
    self.observation_space._np_random = self.np_random
    return self.observation_space.sample(), {}


def _reset_default_seed(self: GenericTestEnv, seed=23, options=None):
    super(GenericTestEnv, self).reset(seed=seed)
    self.observation_space._np_random = (  # pyright: ignore [reportPrivateUsage]
        self.np_random
    )
    return self.observation_space.sample(), {}


def _buffer_reusing_nondeterministic_reset(self, seed=None, options=None):
    """Return a reused buffer whose value changes on every reset."""
    super(GenericTestEnv, self).reset(seed=seed)
    self._reset_count = getattr(self, "_reset_count", 0) + 1
    if not hasattr(self, "_observation_buffer"):
        self._observation_buffer = np.zeros(1, dtype=np.float32)
    self._observation_buffer[...] = self._reset_count
    return self._observation_buffer, {}


def _buffer_reusing_deterministic_reset(self, seed=None, options=None):
    """Reset a reusable observation buffer without drawing random values."""
    super(GenericTestEnv, self).reset(seed=seed)
    if not hasattr(self, "_observation_buffer"):
        self._observation_buffer = np.zeros(1, dtype=np.float32)
    self._observation_buffer[...] = 0
    return self._observation_buffer, {}


def _buffer_reusing_nondeterministic_step(self, action):
    """Mutate one shared observation buffer on every step call."""
    self._step_count = getattr(self, "_step_count", 0) + 1
    self._observation_buffer[...] = self._step_count
    return self._observation_buffer, 0.0, False, False, {}


@pytest.mark.parametrize(
    "test,func,message",
    [
        [
            gym.error.Error,
            lambda self: (self.observation_space.sample(), {}),
            "The `reset` method does not provide a `seed` or `**kwargs` keyword argument.",
        ],
        [
            AssertionError,
            lambda self, seed, *_: (self.observation_space.sample(), {}),
            "Expects the random number generator to have been generated given a seed was passed to reset. Most likely the environment reset function does not call `super().reset(seed=seed)`.",
        ],
        [
            AssertionError,
            _no_super_reset,
            "Most likely the environment reset function does not call `super().reset(seed=seed)` as the random generates are not same when the same seeds are passed to `env.reset`.",
        ],
        [
            AssertionError,
            _super_reset_fixed,
            "Most likely the environment reset function does not call `super().reset(seed=seed)` as the random number generators are not different when different seeds are passed to `env.reset`.",
        ],
        [
            UserWarning,
            _reset_default_seed,
            "The default seed argument in reset should be `None`, otherwise the environment will by default always be deterministic. Actual default: 23",
        ],
    ],
)
def test_check_reset_seed_determinism(test, func: Callable, message: str):
    """Tests the check reset seed function works as expected."""
    if test is UserWarning:
        with pytest.warns(
            UserWarning, match=f"^\\x1b\\[33mWARN: {re.escape(message)}\\x1b\\[0m$"
        ):
            check_reset_seed_determinism(GenericTestEnv(reset_func=func))
    else:
        with pytest.raises(test, match=f"^{re.escape(message)}$"):
            check_reset_seed_determinism(GenericTestEnv(reset_func=func))


def test_check_reset_seed_determinism_snapshots_reused_observations():
    """Detect nondeterministic resets even when an env reuses its buffer."""
    observation_space = spaces.Box(0, 100, (1,), dtype=np.float32)
    env = GenericTestEnv(
        observation_space=observation_space,
        reset_func=_buffer_reusing_nondeterministic_reset,
    )

    with pytest.raises(
        AssertionError,
        match=r"Using `env.reset\(seed=123\)` is non-deterministic as the observations are not equivalent.",
    ):
        check_reset_seed_determinism(env)


def _deprecated_return_info(
    self, return_info: bool = False
) -> tuple[ObsType, dict] | ObsType:
    """function to simulate the signature and behavior of a `reset` function with the deprecated `return_info` optional argument"""
    if return_info:
        return self.observation_space.sample(), {}
    else:
        return self.observation_space.sample()


def _reset_var_keyword_kwargs(self, kwargs):
    return self.observation_space.sample(), {}


def _reset_return_info_type(self, seed=None, options=None):
    """Returns a `list` instead of a `tuple`. This function is used to make sure `env_checker` correctly
    checks that the return type of `env.reset()` is a `tuple`"""
    return [self.observation_space.sample(), {}]


def _reset_return_info_length(self, seed=None, options=None):
    return 1, 2, 3


def _return_info_obs_outside(self, seed=None, options=None):
    return self.observation_space.sample() + self.observation_space.high, {}


def _return_info_not_dict(self, seed=None, options=None):
    return self.observation_space.sample(), ["key", "value"]


@pytest.mark.parametrize(
    "test,func,message",
    [
        [
            AssertionError,
            _reset_return_info_type,
            "The result returned by `env.reset()` was not a tuple of the form `(obs, info)`, where `obs` is a observation and `info` is a dictionary containing additional information. Actual type: `<class 'list'>`",
        ],
        [
            AssertionError,
            _reset_return_info_length,
            "Calling the reset method did not return a 2-tuple, actual length: 3",
        ],
        [
            AssertionError,
            _return_info_obs_outside,
            "The first element returned by `env.reset()` is not within the observation space.",
        ],
        [
            AssertionError,
            _return_info_not_dict,
            "The second element returned by `env.reset()` was not a dictionary, actual type: <class 'list'>",
        ],
    ],
)
def test_check_reset_return_type(test, func: Callable, message: str):
    """Tests the check `env.reset()` function has a correct return type."""

    with pytest.raises(test, match=f"^{re.escape(message)}$"):
        check_reset_return_type(GenericTestEnv(reset_func=func))


@pytest.mark.parametrize(
    "test,func,message",
    [
        [
            UserWarning,
            _deprecated_return_info,
            (
                "`return_info` is deprecated as an optional argument to `reset`. `reset`"
                "should now always return `obs, info` where `obs` is an observation, and `info` is a dictionary"
                "containing additional information."
            ),
        ],
    ],
)
def test_check_reset_return_info_deprecation(test, func: Callable, message: str):
    """Tests that return_info has been correct deprecated as an argument to `env.reset()`."""

    with pytest.warns(test, match=f"^\\x1b\\[33mWARN: {re.escape(message)}\\x1b\\[0m$"):
        check_reset_return_info_deprecation(GenericTestEnv(reset_func=func))


def test_check_seed_deprecation():
    """Tests that `check_seed_deprecation()` throws a warning if `env.seed()` has not been removed."""

    message = """Official support for the `seed` function is dropped. Standard practice is to reset gymnasium environments using `env.reset(seed=<desired seed>)`"""

    env = GenericTestEnv()

    def seed(seed):
        return

    with pytest.warns(
        UserWarning, match=f"^\\x1b\\[33mWARN: {re.escape(message)}\\x1b\\[0m$"
    ):
        env.seed = seed
        assert callable(env.seed)
        check_seed_deprecation(env)

    with warnings.catch_warnings(record=True) as caught_warnings:
        env.seed = []
        check_seed_deprecation(env)
        env.seed = 123
        check_seed_deprecation(env)
        del env.seed
        check_seed_deprecation(env)
        assert len(caught_warnings) == 0


def test_check_reset_options():
    """Tests the check_reset_options function."""
    with pytest.raises(
        gym.error.Error,
        match=re.escape(
            "The `reset` method does not provide an `options` or `**kwargs` keyword argument"
        ),
    ):
        check_reset_options(GenericTestEnv(reset_func=lambda self: (0, {})))


@pytest.mark.parametrize(
    "test,step_func,message",
    [
        [
            AssertionError,
            lambda self, action: (np.random.normal(), 0, False, False, {}),
            "Deterministic step observations are not equivalent for the same seed and action",
        ],
        [
            AssertionError,
            lambda self, action: (0, np.random.normal(), False, False, {}),
            "Deterministic step rewards are not equivalent for the same seed and action",
        ],
        [
            AssertionError,
            lambda self, action: (0, 0, False, False, {"value": np.random.normal()}),
            "Deterministic step info are not equivalent for the same seed and action",
        ],
        [
            AssertionError,
            lambda self, action: (0, 0, False, True, {}),
            "Environment truncates after 1 step, something has gone very wrong.",
        ],
        [
            AssertionError,
            lambda self, action: (0, 0, False, np.True_, {}),
            "Environment truncates after 1 step, something has gone very wrong.",
        ],
    ],
)
def test_check_step_determinism(test, step_func, message: str):
    """Tests the check_step_determinism function."""
    with pytest.raises(test, match=f"^{re.escape(message)}$"):
        check_step_determinism(GenericTestEnv(step_func=step_func))


@pytest.mark.parametrize("second_draw_count", (1, 2))
@pytest.mark.parametrize("declared_nondeterministic", (False, True))
def test_check_step_determinism_rng_state(second_draw_count, declared_nondeterministic):
    """Compare RNG state even when the first transition's outputs are identical."""
    draw_counts = iter((1, second_draw_count))

    def step_func(self, action):
        self.np_random.random(next(draw_counts))
        return np.zeros(1, dtype=np.float32), 0.0, False, False, {}

    env = GenericTestEnv(step_func=step_func)
    env.spec.nondeterministic = declared_nondeterministic
    check_reset_seed_determinism(env)

    if second_draw_count != 1 and not declared_nondeterministic:
        with pytest.raises(
            AssertionError,
            match="not properly been updated after step",
        ):
            check_step_determinism(env)
    else:
        check_step_determinism(env)


def test_check_step_determinism_snapshots_reused_observations():
    """Detect a changing step result before a reused buffer is overwritten."""
    observation_space = spaces.Box(0, 100, (1,), dtype=np.float32)
    env = GenericTestEnv(
        observation_space=observation_space,
        reset_func=_buffer_reusing_deterministic_reset,
        step_func=_buffer_reusing_nondeterministic_step,
    )

    with pytest.raises(
        AssertionError,
        match="Deterministic step observations are not equivalent for the same seed and action",
    ):
        check_step_determinism(env)


def _buffer_reusing_info_reset(self, seed=None, options=None):
    """Return a reused info dictionary, mutated in place on every call."""
    super(GenericTestEnv, self).reset(seed=seed)
    self._info = getattr(self, "_info", {})
    self._info["count"] = 0
    return self.observation_space.sample(), self._info


def _buffer_reusing_info_step(self, action):
    """Mutate one shared info dictionary on every step call."""
    self._info["count"] += 1
    return self.observation_space.sample(), 0.0, False, False, self._info


def _buffer_viewing_reset(self, seed=None, options=None):
    """Return a new view of a reused buffer, which is not the same object but shares its memory."""
    super(GenericTestEnv, self).reset(seed=seed)
    self._observation_buffer = getattr(
        self, "_observation_buffer", np.zeros(1, dtype=np.float32)
    )
    self._observation_buffer[...] = 0
    return self._observation_buffer[:], {}


def _buffer_viewing_step(self, action):
    """Mutate one shared observation buffer, returning a new view of it on every step call."""
    self._observation_buffer += 1
    return self._observation_buffer[:], 0.0, False, False, {}


def test_check_returned_data_not_reused_buffer_view():
    """A new view of a reused buffer must be rejected, as modifying it modifies the older view."""
    env = GenericTestEnv(
        observation_space=spaces.Box(0, 100, (1,), dtype=np.float32),
        reset_func=_buffer_viewing_reset,
        step_func=_buffer_viewing_step,
    )

    with pytest.raises(AssertionError, match="share an object"):
        check_returned_data_not_reused(env)


@pytest.mark.parametrize(
    "data_1,data_2,shared",
    [
        (np.zeros(3), np.zeros(3), False),
        (0, 0, False),
        ("abc", "abc", False),
        ({"a": np.zeros(3)}, {"a": np.zeros(3)}, False),
        # differing types and keys mean there is nothing that can be shared
        (np.zeros(3), 0, False),
        ({"a": np.zeros(3)}, {"b": np.zeros(3)}, False),
    ],
    ids=["arrays", "ints", "strs", "dicts", "differing types", "differing keys"],
)
def test_data_shares_objects_distinct(data_1, data_2, shared):
    """Distinct data must never be reported as sharing an object."""
    assert data_shares_objects(data_1, data_2) is shared


def test_data_shares_objects_shared():
    """Every mutable container and a view of an array must be detected as shared."""
    array, dictionary = np.zeros(3), {"a": np.zeros(3)}

    assert data_shares_objects(array, array)
    assert data_shares_objects(array, array[:])
    assert data_shares_objects(dictionary, dictionary)
    assert data_shares_objects({"a": array}, {"a": array})
    assert data_shares_objects((array,), (array,))
    assert data_shares_objects(
        np.array([dictionary], dtype=object), np.array([dictionary], dtype=object)
    )


def test_check_returned_data_not_reused():
    """A reused observation buffer must be rejected as users keep the data returned to them."""
    env = GenericTestEnv(
        observation_space=spaces.Box(0, 100, (1,), dtype=np.float32),
        reset_func=_buffer_reusing_deterministic_reset,
        step_func=_buffer_reusing_nondeterministic_step,
    )

    with pytest.raises(
        AssertionError,
        match=re.escape(
            "The observations returned by `env.reset() (call 1)` and `env.step() (call 2)` "
            "share an object"
        ),
    ):
        check_returned_data_not_reused(env)


def test_check_returned_data_not_reused_info():
    """A reused info dictionary must be rejected in the same way as a reused observation."""
    env = GenericTestEnv(
        reset_func=_buffer_reusing_info_reset, step_func=_buffer_reusing_info_step
    )

    with pytest.raises(
        AssertionError,
        match=re.escape(
            "The infos returned by `env.reset() (call 1)` and `env.step() (call 2)` "
            "share an object"
        ),
    ):
        check_returned_data_not_reused(env)


@pytest.mark.parametrize(
    "reset_info, step_info, mismatched_key",
    [
        ({}, {}, None),
        ({"x": 0.0}, {"x": 1.0}, None),
        ({"x": np.zeros(2)}, {"x": np.ones(2)}, None),
        # keys in only one of the infos are allowed, e.g., reward terms are only known after a step
        ({"x": 0.0, "start": 1}, {"x": 1.0, "reward_ctrl": -0.1}, None),
        ({"agent": {"hp": 1, "start": 1}}, {"agent": {"hp": 2, "hit": True}}, None),
        # the elements of tuples and lists are not compared
        ({"visited": []}, {"visited": [3]}, None),
        ({"position": (1, 2)}, {"position": (0.5, 2)}, None),
        # different types
        ({"prob": 1}, {"prob": 0.5}, "prob"),
        ({"x": 0.0}, {"x": np.float64(1)}, "x"),
        ({"x": True}, {"x": np.True_}, "x"),
        ({"x": [1, 2]}, {"x": np.zeros(2)}, "x"),
        ({"last_action": None}, {"last_action": 1}, "last_action"),
        ({"agent": None}, {"agent": {"hp": 1}}, "agent"),
        # different array dtype or shape
        ({"x": np.zeros(2, np.float32)}, {"x": np.zeros(2)}, "x"),
        ({"x": np.zeros(2)}, {"x": np.zeros(3)}, "x"),
        # nested values are reported with their top-level key
        ({"agent": {"hp": 1}}, {"agent": {"hp": 0.5}}, "agent"),
    ],
)
def test_check_reset_step_info_types(reset_info, step_info, mismatched_key):
    """Tests that a warning is raised if `reset` and `step` return an info key with different types."""

    def reset_func(self, seed=None, options=None):
        super(GenericTestEnv, self).reset(seed=seed)
        return self.observation_space.sample(), reset_info

    def step_func(self, action):
        return self.observation_space.sample(), 0.0, False, False, step_info

    env = GenericTestEnv(reset_func=reset_func, step_func=step_func)
    if mismatched_key is None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_reset_step_info_types(env)
    else:
        with pytest.warns(
            UserWarning,
            match=re.escape(f"`info[{mismatched_key!r}]` has a different type"),
        ):
            check_reset_step_info_types(env)


def test_check_returned_data_not_reused_immutable_info_value():
    """Returning the same immutable info value on every call is safe and must be allowed."""
    constant = ("unchanging", 3)

    def reset_func(self, seed=None, options=None):
        super(GenericTestEnv, self).reset(seed=seed)
        return self.observation_space.sample(), {"constant": constant}

    def step_func(self, action):
        return self.observation_space.sample(), 0, False, False, {"constant": constant}

    check_returned_data_not_reused(
        GenericTestEnv(reset_func=reset_func, step_func=step_func)
    )


@pytest.mark.parametrize(
    "env, error_type, message",
    [
        [
            "Error",
            TypeError,
            "The environment must inherit from the gymnasium.Env class, actual class: <class 'str'>. See https://gymnasium.farama.org/introduction/create_custom_env/ for more info.",
        ],
        [
            GenericTestEnv(action_space=None),
            AttributeError,
            "The environment must specify an action space. See https://gymnasium.farama.org/introduction/create_custom_env/ for more info.",
        ],
        [
            GenericTestEnv(observation_space=None),
            AttributeError,
            "The environment must specify an observation space. See https://gymnasium.farama.org/introduction/create_custom_env/ for more info.",
        ],
    ],
)
def test_check_env(env: gym.Env, error_type, message: str):
    """Tests the check_env function works as expected."""
    with pytest.raises(error_type, match=f"^{re.escape(message)}$"):
        check_env(env)


def test_check_env_torch():
    """Tests that check_env converts and checks PyTorch environments."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("array_api_compat")

    class TorchEnv(gym.Env):
        metadata = {"torch": True}

        def __init__(self, action_space):
            self.observation_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
            self.action_space = action_space

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return torch.zeros(2), {"data": torch.ones(1)}

        def step(self, action):
            assert isinstance(action, torch.Tensor)
            return (
                torch.zeros(2),
                torch.tensor(0.0),
                torch.tensor(False),
                torch.tensor(False),
                {"data": torch.ones(1)},
            )

    for action_space in (
        spaces.Discrete(2),
        spaces.Box(-1.0, 1.0, (2,), np.float32),
    ):
        with warnings.catch_warnings(record=True) as caught_warnings:
            check_env(TorchEnv(action_space), skip_render_check=True)
        caught_warnings = [
            warning
            for warning in caught_warnings
            if str(warning.message) not in CHECK_ENV_IGNORE_WARNINGS
        ]
        assert len(caught_warnings) == 0, [
            warning.message for warning in caught_warnings
        ]


def test_check_env_torch_missing_dependency(monkeypatch):
    """Tests that check_env raises DependencyNotInstalled when torch is unavailable."""
    monkeypatch.setitem(sys.modules, "torch", None)

    env = GenericTestEnv()
    env.metadata = {**env.metadata, "torch": True}

    with pytest.raises(gym.error.DependencyNotInstalled):
        check_env(env)


@pytest.mark.parametrize("metadata", [{}, {"render_modes": None}])
def test_check_env_missing_render_modes(metadata):
    """Tests that `check_env` warns, rather than raising a `KeyError`, when the render modes are not declared."""
    with pytest.warns(
        UserWarning, match=re.escape("Not able to test alternative render modes")
    ):
        check_env(GenericTestEnv(metadata=metadata))
