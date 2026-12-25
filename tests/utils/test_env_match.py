"""Tests for `gymnasium.utils.env_match.check_environments_match`."""

import re

import numpy as np
import pytest

from gymnasium import spaces
from gymnasium.utils.env_match import check_environments_match
from gymnasium.wrappers import RenderCollection
from tests.testing_env import GenericTestEnv


def _fixed_obs_reset_func(self, *, seed=None, options=None):
    """Reset function that returns a constant observation shared between test envs."""
    super(GenericTestEnv, self).reset(seed=seed)
    return np.array([0.5, 0.5], dtype=np.float32), {}


def _fixed_obs_step_func(self, action):
    """Step function that returns a constant observation shared between test envs."""
    return np.array([0.5, 0.5], dtype=np.float32), 0.0, False, False, {}


def _make_env(observation_space):
    """Create a test env with a fixed observation and the given observation space."""
    return GenericTestEnv(
        action_space=spaces.Discrete(2),
        observation_space=observation_space,
        reset_func=_fixed_obs_reset_func,
        step_func=_fixed_obs_step_func,
    )


def test_matching_environments():
    """Two identical environments pass the check."""
    env_a = _make_env(spaces.Box(0, 1, (2,), dtype=np.float32))
    env_b = _make_env(spaces.Box(0, 1, (2,), dtype=np.float32))
    check_environments_match(env_a, env_b, num_steps=5)


def test_mismatched_observation_space():
    """Environments with different observation spaces are rejected, even when the observations are equal."""
    env_a = _make_env(spaces.Box(0, 1, (2,), dtype=np.float32))
    env_b = _make_env(spaces.Box(0, 2, (2,), dtype=np.float32))
    with pytest.raises(AssertionError):
        check_environments_match(env_a, env_b, num_steps=0)


def test_mismatched_observation_space_skip_obs():
    """`skip_obs=True` skips the observation space equivalence check."""
    env_a = _make_env(spaces.Box(0, 1, (2,), dtype=np.float32))
    env_b = _make_env(spaces.Box(0, 2, (2,), dtype=np.float32))
    check_environments_match(env_a, env_b, num_steps=0, skip_obs=True)


def test_mismatched_action_space():
    """Environments with different action spaces are rejected."""
    env_a = GenericTestEnv(
        action_space=spaces.Discrete(2),
        reset_func=_fixed_obs_reset_func,
    )
    env_b = GenericTestEnv(
        action_space=spaces.Discrete(3),
        reset_func=_fixed_obs_reset_func,
    )
    with pytest.raises(AssertionError):
        check_environments_match(env_a, env_b, num_steps=0)


def _make_render_env(render_func, render_mode="rgb_array"):
    """Create a test env with a fixed observation that renders with `render_func`."""
    return GenericTestEnv(
        action_space=spaces.Discrete(2),
        observation_space=spaces.Box(0, 1, (2,), dtype=np.float32),
        reset_func=_fixed_obs_reset_func,
        step_func=_fixed_obs_step_func,
        render_func=render_func,
        render_mode=render_mode,
        metadata={"render_modes": [render_mode]},
    )


def _rgb_render_func(self):
    """Render function that returns a constant RGB frame."""
    return np.zeros((4, 4, 3), dtype=np.uint8)


def _rgbd_render_func(self):
    """Render function that returns a constant (RGB, depth) frame pair."""
    return np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((4, 4), dtype=np.float32)


@pytest.mark.parametrize(
    "make_env",
    [
        lambda: RenderCollection(_make_render_env(_rgb_render_func)),
        lambda: _make_render_env(_rgbd_render_func, render_mode="rgbd_tuple"),
    ],
    ids=["rgb_array_list", "rgbd_tuple"],
)
def test_matching_environments_with_multiple_render_frames(make_env):
    """Identical environments whose `render` returns a list or tuple of frames pass the check."""
    check_environments_match(make_env(), make_env(), num_steps=5)


def test_mismatched_render_frame_list():
    """Environments whose frame lists differ are rejected."""
    env_a = RenderCollection(_make_render_env(_rgb_render_func))
    env_b = RenderCollection(
        _make_render_env(lambda self: np.ones((4, 4, 3), dtype=np.uint8))
    )
    with pytest.raises(AssertionError):
        check_environments_match(env_a, env_b, num_steps=0)


def test_mismatched_render_shape():
    """Environments whose renders have different shapes are rejected."""
    env_a = _make_render_env(_rgb_render_func)
    env_b = _make_render_env(lambda self: np.zeros((5, 5, 3), dtype=np.uint8))
    with pytest.raises(AssertionError):
        check_environments_match(env_a, env_b, num_steps=0)


def _make_info_env(reset_infos, step_info, terminated=False):
    """Create a test env whose n-th reset returns `reset_infos[n]` and whose steps return `step_info`."""
    resets = iter(reset_infos)

    def reset_func(self, *, seed=None, options=None):
        super(GenericTestEnv, self).reset(seed=seed)
        return np.array([0.5, 0.5], dtype=np.float32), next(resets)

    def step_func(self, action):
        return np.array([0.5, 0.5], dtype=np.float32), 0.0, terminated, False, step_info

    return GenericTestEnv(
        action_space=spaces.Discrete(2),
        observation_space=spaces.Box(0, 1, (2,), dtype=np.float32),
        reset_func=reset_func,
        step_func=step_func,
    )


@pytest.mark.parametrize(
    "make_env, num_steps, message",
    [
        (
            lambda info: _make_info_env([info], {}),
            0,
            "resetting info keys are not a superset, ",
        ),
        (
            lambda info: _make_info_env([{}], info),
            1,
            "stepping info keys are not a superset in step = 0, ",
        ),
        (
            lambda info: _make_info_env([{}, info], {}, terminated=True),
            1,
            "resetting info keys are not a superset in step = 0, ",
        ),
    ],
    ids=["reset", "step", "reset_after_termination"],
)
def test_keys_superset_message_names_missing_keys(make_env, num_steps, message):
    """The `keys-superset` error names the keys of `info_a` that `info_b` lacks."""
    env_a = make_env({"x_position": 0, "reward_ctrl": 0})
    env_b = make_env({"x_position": 0, "extra": 0})
    expected = message + "keys not present in info_b are: {'reward_ctrl'}"
    with pytest.raises(AssertionError, match=re.escape(expected)):
        check_environments_match(
            env_a, env_b, num_steps=num_steps, info_comparison="keys-superset"
        )


@pytest.mark.parametrize(
    "make_env, num_steps, message",
    [
        (
            lambda info: _make_info_env([info], {}),
            0,
            "resetting info is not a superset, ",
        ),
        (
            lambda info: _make_info_env([{}], info),
            1,
            "stepping info is not a superset in step = 0, ",
        ),
        (
            lambda info: _make_info_env([{}, info], {}, terminated=True),
            1,
            "resetting info is not a superset in step = 0, ",
        ),
    ],
    ids=["reset", "step", "reset_after_termination"],
)
def test_superset_message_names_missing_keys(make_env, num_steps, message):
    """The `superset` error names the keys of `info_a` that `info_b` lacks instead of raising a `KeyError`."""
    env_a = make_env({"x_position": 0, "reward_ctrl": 0})
    env_b = make_env({"x_position": 0, "extra": 0})
    expected = message + "keys not present in info_b are: {'reward_ctrl'}"
    with pytest.raises(AssertionError, match=re.escape(expected)):
        check_environments_match(
            env_a, env_b, num_steps=num_steps, info_comparison="superset"
        )
