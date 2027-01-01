"""Test suite of HumanRendering wrapper."""

import re

import pytest

import gymnasium as gym
from gymnasium.wrappers import HumanRendering, RenderCollection
from tests.testing_env import GenericTestEnv


def test_human_rendering():
    for mode in ["rgb_array", "rgb_array_list"]:
        env = HumanRendering(
            gym.make("CartPole-v1", render_mode=mode, disable_env_checker=True)
        )
        assert env.render_mode == "human"
        env.reset()

        for _ in range(75):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()

        env.close()

    env = gym.make("CartPole-v1", render_mode="human")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected env.render_mode to be one of ['rgb_array', 'rgb_array_list', 'depth_array', 'depth_array_list'] but got 'human'"
        ),
    ):
        HumanRendering(env)
    env.close()


@pytest.mark.parametrize(
    "metadata", [{"render_fps": 30}, {"render_fps": 30, "render_modes": None}]
)
def test_missing_or_none_render_modes(metadata):
    env = GenericTestEnv(metadata=dict(metadata))
    env.render_mode = "rgb_array"
    original_metadata = dict(env.metadata)

    human_env = HumanRendering(env)
    assert human_env.render_mode == "human"
    assert human_env.metadata["render_modes"] == ["human"]
    assert env.metadata == original_metadata
    human_env.close()

    collection_env = RenderCollection(env)
    assert collection_env.render_mode == "rgb_array_list"
    assert collection_env.metadata["render_modes"] == ["rgb_array_list"]
    assert env.metadata == original_metadata
    collection_env.close()
