"""Test suite of HumanRendering wrapper."""

import re
from unittest.mock import Mock

import pytest

import gymnasium as gym
from gymnasium.vector import SyncVectorEnv
from gymnasium.wrappers.vector import HumanRendering
from tests.testing_env import GenericTestEnv

pygame = pytest.importorskip("pygame")


@pytest.fixture(autouse=True)
def no_frame_rate_limit(monkeypatch):
    """Render as fast as possible, rather than waiting to match ``render_fps``."""
    monkeypatch.setattr(pygame.time, "Clock", Mock)


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Ant-v4"])
@pytest.mark.parametrize("num_envs", [1, 3, 9])
@pytest.mark.parametrize("screen_size", [None, (400, 300), (300, 600), (600, 600)])
def test_num_envs_screen_size(env_id, num_envs, screen_size):
    envs = gym.make_vec(env_id, num_envs=num_envs, render_mode="rgb_array")
    envs = HumanRendering(envs, screen_size=screen_size)

    assert envs.render_mode == "human"

    envs.reset()
    for _ in range(25):
        envs.step(envs.action_space.sample())
    envs.close()


def test_render_modes():
    envs = HumanRendering(
        gym.make_vec("CartPole-v1", num_envs=3, render_mode="rgb_array_list")
    )
    assert envs.render_mode == "human"

    envs.reset()
    for _ in range(25):
        envs.step(envs.action_space.sample())
    envs.close()

    # HumanRenderer on human renderer should not work
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected env.render_mode to be one of ['rgb_array', 'rgb_array_list', 'depth_array', 'depth_array_list'] but got 'human'"
        ),
    ):
        HumanRendering(envs)


@pytest.mark.parametrize(
    "metadata", [{"render_fps": 30}, {"render_fps": 30, "render_modes": None}]
)
def test_missing_or_none_render_modes(metadata):
    base_envs = [
        lambda m=dict(metadata): GenericTestEnv(metadata=m, render_mode="rgb_array")
        for _ in range(2)
    ]
    envs = SyncVectorEnv(base_envs)
    original_metadata = dict(envs.metadata)

    wrapped_envs = HumanRendering(envs)
    try:
        assert wrapped_envs.render_mode == "human"
        assert wrapped_envs.metadata["render_modes"] == ["human"]
        assert envs.metadata == original_metadata
    finally:
        wrapped_envs.close()
