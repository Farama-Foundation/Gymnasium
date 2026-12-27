"""Test suite of AddWhiteNoise and ObstructView wrapper."""

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.wrappers import AddWhiteNoise, HumanRendering, ObstructView


def test_white_noise_rendering():
    for mode in ["rgb_array"]:
        env = gym.make("CartPole-v1", render_mode=mode, disable_env_checker=True)
        env = AddWhiteNoise(env, probability_of_noise_per_pixel=0.5)
        env = HumanRendering(env)

        assert env.render_mode == "human"
        env.reset()

        for _ in range(75):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()

        env.close()

        env = gym.make("CartPole-v1", render_mode=mode, disable_env_checker=True)
        env = ObstructView(env, obstructed_pixels_ratio=0.5, obstruction_width=100)
        env = HumanRendering(env)

        assert env.render_mode == "human"
        env.reset()

        for _ in range(75):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()

        env.close()


@pytest.mark.parametrize("is_noise_grayscale", [False, True])
@pytest.mark.parametrize(
    "wrapper, kwargs",
    [
        (AddWhiteNoise, {"probability_of_noise_per_pixel": 0.5}),
        (ObstructView, {"obstructed_pixels_ratio": 0.5, "obstruction_width": 20}),
    ],
)
def test_noise_rendering_dtype(wrapper, kwargs, is_noise_grayscale):
    """Tests that the noisy frames keep the uint8 dtype of the environment's frames."""
    env = gym.make("CartPole-v1", render_mode="rgb_array", disable_env_checker=True)
    env = wrapper(env, is_noise_grayscale=is_noise_grayscale, **kwargs)
    env.reset(seed=123)

    frame = env.render()
    assert frame.dtype == np.uint8
    assert frame.shape == env.env.render().shape

    env.close()


NOISE_WRAPPERS = [
    (AddWhiteNoise, {"probability_of_noise_per_pixel": 0.1}),
    (ObstructView, {"obstructed_pixels_ratio": 0.1, "obstruction_width": 4}),
]


@pytest.mark.parametrize("wrapper, kwargs", NOISE_WRAPPERS)
def test_rendering_does_not_change_seeded_rollout(wrapper, kwargs):
    """Tests that calling `render` leaves a seeded rollout of a stochastic env unchanged."""
    actions = [1, 2, 2, 1, 1, 2, 1, 2, 2, 1, 1, 2]

    def rollout(render):
        env = gym.make("FrozenLake-v1", is_slippery=True, render_mode="rgb_array")
        env = wrapper(env, **kwargs)
        obs, _ = env.reset(seed=7)
        states = [int(obs)]
        for action in actions:
            if render:
                env.render()
            obs, _, terminated, truncated, _ = env.step(action)
            states.append(int(obs))
            if terminated or truncated:
                break
        env.close()
        return states

    assert rollout(render=False) == rollout(render=True)


@pytest.mark.parametrize("wrapper, kwargs", NOISE_WRAPPERS)
def test_noise_is_reproducible_under_seed(wrapper, kwargs):
    """Tests that the same reset seed gives the same noisy frames."""
    env = wrapper(
        gym.make("FrozenLake-v1", render_mode="rgb_array"),
        is_noise_grayscale=True,
        **kwargs,
    )

    env.reset(seed=3)
    first = env.render()
    env.reset(seed=3)
    assert np.array_equal(first, env.render())

    env.reset(seed=4)
    assert not np.array_equal(first, env.render())
    env.close()
