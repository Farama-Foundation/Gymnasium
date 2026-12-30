"""Test suite for Autoreset wrapper."""

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.envs.registration import EnvSpec
from gymnasium.vector import AutoresetMode
from gymnasium.wrappers import Autoreset
from tests.testing_env import GenericTestEnv


def autoreset_reset_func(self: gym.Env, seed=None, options=None):
    self.count = 0
    return np.array([self.count]), {"count": self.count}


def autoreset_step_func(self: gym.Env, action: int):
    self.count += 1
    return (
        np.array([self.count]),  # Obs
        self.count > 2,  # Reward
        self.count > 2,  # Terminated
        False,  # Truncated
        {"count": self.count},  # Info
    )


def test_autoreset_wrapper_autoreset():
    """Tests the autoreset wrapper actually automatically resets correctly."""
    env = GenericTestEnv(reset_func=autoreset_reset_func, step_func=autoreset_step_func)
    env = Autoreset(env)

    obs, info = env.reset()
    assert obs == np.array([0])
    assert info == {"count": 0}

    action = 0
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs == np.array([1])
    assert reward == 0
    assert (terminated or truncated) is False
    assert info == {"count": 1}

    obs, reward, terminated, truncated, info = env.step(action)
    assert obs == np.array([2])
    assert (terminated or truncated) is False
    assert reward == 0
    assert info == {"count": 2}

    obs, reward, terminated, truncated, info = env.step(action)
    assert obs == np.array([3])
    assert (terminated or truncated) is True
    assert reward == 1
    assert info == {"count": 3}

    obs, reward, terminated, truncated, info = env.step(action)
    assert obs == np.array([0])
    assert reward == 0
    assert (terminated or truncated) is False
    assert info == {"count": 0}

    env.close()


def test_autoreset_wrapper_same_step_autoreset():
    """Tests the autoreset wrapper resets within the terminating step for same-step autoreset."""
    env = GenericTestEnv(reset_func=autoreset_reset_func, step_func=autoreset_step_func)
    env = Autoreset(env, autoreset_mode=AutoresetMode.SAME_STEP)
    assert env.metadata["autoreset_mode"] == AutoresetMode.SAME_STEP

    obs, info = env.reset()
    assert obs == np.array([0])
    assert info == {"count": 0}

    for count in (1, 2):
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs == np.array([count])
        assert reward == 0
        assert (terminated or truncated) is False
        assert info == {"count": count}

    # The terminating step returns the reset observation and info with the final observation and info
    obs, reward, terminated, truncated, info = env.step(0)
    assert obs == np.array([0])
    assert reward == 1
    assert (terminated or truncated) is True
    assert info["count"] == 0
    assert info["final_obs"] == np.array([3])
    assert info["final_info"] == {"count": 3}

    # The next step is the first step of the next episode
    obs, reward, terminated, truncated, info = env.step(0)
    assert obs == np.array([1])
    assert reward == 0
    assert (terminated or truncated) is False
    assert info == {"count": 1}

    env.close()


@pytest.mark.parametrize(
    "autoreset_mode, expected",
    [
        (AutoresetMode.NEXT_STEP, AutoresetMode.NEXT_STEP),
        ("NextStep", AutoresetMode.NEXT_STEP),
        ("SameStep", AutoresetMode.SAME_STEP),
    ],
)
def test_autoreset_wrapper_metadata(autoreset_mode, expected):
    env = GenericTestEnv(reset_func=autoreset_reset_func, step_func=autoreset_step_func)
    env = Autoreset(env, autoreset_mode=autoreset_mode)
    assert env.autoreset_mode == expected
    assert env.metadata["autoreset_mode"] == expected
    # The wrapped environment's metadata isn't modified
    assert "autoreset_mode" not in env.env.metadata


@pytest.mark.parametrize(
    "autoreset_mode", [AutoresetMode.NEXT_STEP, AutoresetMode.SAME_STEP, "SameStep"]
)
def test_autoreset_wrapper_spec_json(autoreset_mode):
    """Tests that an `Autoreset` environment can be recreated from its spec serialised to json."""
    env = Autoreset(gym.make("CartPole-v1"), autoreset_mode=autoreset_mode)

    recreated_env = gym.make(EnvSpec.from_json(env.spec.to_json()))
    assert isinstance(recreated_env, Autoreset)
    assert recreated_env.autoreset_mode == env.autoreset_mode


def test_autoreset_wrapper_disabled():
    env = GenericTestEnv(reset_func=autoreset_reset_func, step_func=autoreset_step_func)
    with pytest.raises(ValueError, match="DISABLED"):
        Autoreset(env, autoreset_mode=AutoresetMode.DISABLED)


@pytest.mark.parametrize("mode", [AutoresetMode.NEXT_STEP, AutoresetMode.SAME_STEP])
@pytest.mark.parametrize("max_steps", [4, 50])
@pytest.mark.parametrize(
    "wrapper, kwargs",
    [
        (gym.wrappers.DelayObservation, {"delay": 2}),
        (gym.wrappers.TimeAwareObservation, {}),
        (gym.wrappers.TimeAwareObservation, {"flatten": False, "normalize_time": True}),
        (gym.wrappers.FrameStackObservation, {"stack_size": 3}),
        (gym.wrappers.FrameStackObservation, {"stack_size": 3, "padding_type": "zero"}),
        (
            gym.wrappers.FrameStackObservation,
            {"stack_size": 3, "padding_type": np.full(4, 0.1, dtype=np.float32)},
        ),
    ],
)
def test_autoreset_observations(mode, max_steps, wrapper, kwargs):
    """Observation state should restart on the same step in either wrapper order."""
    env = wrapper(
        Autoreset(gym.make("CartPole-v1", max_episode_steps=max_steps), mode), **kwargs
    )
    reference = Autoreset(
        wrapper(gym.make("CartPole-v1", max_episode_steps=max_steps), **kwargs), mode
    )
    env.reset(seed=0)
    reference.reset(seed=0)
    reset_after_done = True
    for _ in range(35):
        obs, _, terminated, truncated, _ = env.step(0)
        expected, _, _, _, _ = reference.step(0)
        assert env.observation_space.contains(obs)
        np.testing.assert_equal(obs, expected)
        if reset_after_done and (terminated or truncated):
            env.reset()
            reference.reset()
            reset_after_done = False
    env.close()
    reference.close()


@pytest.mark.parametrize(
    "wrapper", [gym.wrappers.RepeatAction, gym.wrappers.MaxAndSkipObservation]
)
def test_autoreset_action_repetition(wrapper):
    """The next-step reset must not repeat the action in the new episode."""
    env = wrapper(Autoreset(gym.make("CartPole-v1", max_episode_steps=4)), 4)
    reference = Autoreset(wrapper(gym.make("CartPole-v1", max_episode_steps=4), 4))
    env.reset(seed=0)
    reference.reset(seed=0)
    for _ in range(3):
        np.testing.assert_equal(env.step(1), reference.step(1))
    env.close()
    reference.close()
