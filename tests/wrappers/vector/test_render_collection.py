"""Test suite for vector RenderCollection wrapper."""

from __future__ import annotations

import re
from functools import partial

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.utils.env_checker import data_equivalence
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv, VectorEnv
from gymnasium.wrappers import RenderCollection
from gymnasium.wrappers.vector import RenderCollection as VectorRenderCollection
from tests.testing_env import GenericTestEnv
from tests.wrappers.vector.utils import EpisodeEndTracker, make_staggered_vector_env


@pytest.mark.parametrize(
    "autoreset_mode, pop_frames, reset_clean",
    [
        (mode, pop_frames, reset_clean)
        for mode in AutoresetMode
        for pop_frames, reset_clean in (
            [(True, True), (False, True)]
            if mode == AutoresetMode.SAME_STEP
            else [(True, True), (False, True), (True, False), (False, False)]
        )
    ],
)
@pytest.mark.parametrize("num_envs", (1, 3))
def test_render_collection_equivalence(
    autoreset_mode: AutoresetMode,
    num_envs: int,
    pop_frames: bool,
    reset_clean: bool,
    num_steps: int = 25,
):
    """Checks equivalence between ``RenderCollection(VectorEnv)`` and ``VectorEnv(RenderCollection)``."""

    def make_base_env():
        return gym.make("CartPole-v1", render_mode="rgb_array")

    wrapper_vector_env: VectorEnv = VectorRenderCollection(
        make_staggered_vector_env(make_base_env, num_envs, autoreset_mode),
        pop_frames=pop_frames,
        reset_clean=reset_clean,
    )
    vector_wrapper_env = make_staggered_vector_env(
        make_base_env,
        num_envs,
        autoreset_mode,
        wrappers=(
            partial(RenderCollection, pop_frames=pop_frames, reset_clean=reset_clean),
        ),
    )

    assert wrapper_vector_env.render_mode == vector_wrapper_env.render_mode
    assert wrapper_vector_env.render_mode == "rgb_array_list"
    assert (
        wrapper_vector_env.metadata["render_modes"]
        == vector_wrapper_env.metadata["render_modes"]
    )

    wrapper_obs, wrapper_info = wrapper_vector_env.reset(seed=123)
    vector_obs, vector_info = vector_wrapper_env.reset(seed=123)
    assert data_equivalence(wrapper_obs, vector_obs)
    assert data_equivalence(wrapper_info, vector_info)
    assert data_equivalence(wrapper_vector_env.render(), vector_wrapper_env.render())

    wrapper_vector_env.action_space.seed(123)
    tracker = EpisodeEndTracker(num_envs)
    for _ in range(num_steps):
        action = wrapper_vector_env.action_space.sample()
        w_obs, w_rew, w_term, w_trunc, w_info = wrapper_vector_env.step(action)
        v_obs, v_rew, v_term, v_trunc, v_info = vector_wrapper_env.step(action)

        assert data_equivalence(w_obs, v_obs)
        assert data_equivalence(w_rew, v_rew)
        assert data_equivalence(w_term, v_term)
        assert data_equivalence(w_trunc, v_trunc)
        assert data_equivalence(w_info, v_info)
        assert data_equivalence(
            wrapper_vector_env.render(), vector_wrapper_env.render()
        )

        dones = tracker.update(w_term, w_trunc)
        if autoreset_mode == AutoresetMode.DISABLED and np.any(dones):
            options = {"reset_mask": dones}
            wrapper_vector_env.reset(options=options)
            vector_wrapper_env.reset(options=options)
            assert data_equivalence(
                wrapper_vector_env.render(), vector_wrapper_env.render()
            )

    tracker.check(num_steps)
    wrapper_vector_env.close()
    vector_wrapper_env.close()


def test_render_collection_same_step_reset_clean_false():
    """With SAME_STEP and reset_clean=False, earlier frames persist across sub-environment resets."""
    num_envs = 2
    envs = VectorRenderCollection(
        make_staggered_vector_env(
            lambda: gym.make("CartPole-v1", render_mode="rgb_array"),
            num_envs,
            AutoresetMode.SAME_STEP,
            episode_lengths=[5, 11],
        ),
        pop_frames=True,
        reset_clean=False,
    )
    try:
        envs.reset(seed=123)
        envs.action_space.seed(123)
        for _ in range(6):
            envs.step(envs.action_space.sample())
        frames = envs.render()
        # 1 initial reset frame + 6 step frames are retained (including the post-reset frame on step 5)
        assert len(frames[0]) == 7
        assert len(frames[1]) == 7
    finally:
        envs.close()


@pytest.mark.parametrize("pop_frames, reset_clean", [(True, True), (False, False)])
def test_render_collection_async_vector_env(pop_frames: bool, reset_clean: bool):
    """Checks RenderCollection with AsyncVectorEnv."""
    num_envs = 2
    envs = VectorRenderCollection(
        AsyncVectorEnv(
            [
                partial(
                    gym.make,
                    "CartPole-v1",
                    render_mode="rgb_array",
                    disable_env_checker=True,
                )
                for _ in range(num_envs)
            ]
        ),
        pop_frames=pop_frames,
        reset_clean=reset_clean,
    )
    try:
        envs.reset(seed=42)
        for _ in range(4):
            envs.step(envs.action_space.sample())

        frames = envs.render()
        assert isinstance(frames, tuple)
        assert len(frames) == num_envs
        assert all(
            isinstance(subenv_frames, list) and len(subenv_frames) == 5
            for subenv_frames in frames
        )
        assert all(
            isinstance(frame, np.ndarray) and frame.ndim == 3
            for subenv_frames in frames
            for frame in subenv_frames
        )

        second_render = envs.render()
        if pop_frames:
            assert second_render == ([], [])
        else:
            assert all(len(subenv_frames) == 5 for subenv_frames in second_render)
    finally:
        envs.close()


def test_render_collection_reset_clean():
    """Checks that reset_clean controls whether frames persist across resets."""
    envs_keep = VectorRenderCollection(
        SyncVectorEnv(
            [
                partial(
                    gym.make,
                    "CartPole-v1",
                    render_mode="rgb_array",
                    disable_env_checker=True,
                )
                for _ in range(2)
            ]
        ),
        pop_frames=False,
        reset_clean=False,
    )
    try:
        envs_keep.reset(seed=123)
        for _ in range(3):
            envs_keep.step(envs_keep.action_space.sample())
        envs_keep.reset(seed=123)
        for _ in range(3):
            envs_keep.step(envs_keep.action_space.sample())
        frames = envs_keep.render()
        assert len(frames) == 2
        assert all(len(subenv_frames) == 8 for subenv_frames in frames)
    finally:
        envs_keep.close()


@pytest.mark.parametrize(
    "render_mode, error_match",
    [
        (None, "Expected env.render_mode to be not None"),
        (
            "rgb_array_list",
            "Expected env.render_mode to not end with '_list', got 'rgb_array_list'",
        ),
    ],
)
def test_render_collection_incompatible_render_mode(
    render_mode: str | None, error_match: str
):
    """Incompatible render modes raise ValueError with the same message as single-env RenderCollection."""
    envs = SyncVectorEnv(
        [lambda m=render_mode: GenericTestEnv(render_mode=m) for _ in range(2)]
    )
    try:
        with pytest.raises(ValueError, match=re.escape(error_match)):
            VectorRenderCollection(envs)
    finally:
        envs.close()


@pytest.mark.parametrize(
    "metadata", [{"render_fps": 30}, {"render_fps": 30, "render_modes": None}]
)
def test_render_collection_missing_or_none_render_modes(metadata: dict):
    """Missing or None render_modes metadata is handled without mutating the wrapped env metadata."""
    envs = SyncVectorEnv(
        [
            lambda m=dict(metadata): GenericTestEnv(metadata=m, render_mode="rgb_array")
            for _ in range(2)
        ]
    )
    original_metadata = dict(envs.metadata)
    wrapped = VectorRenderCollection(envs)
    try:
        assert wrapped.render_mode == "rgb_array_list"
        assert wrapped.metadata["render_modes"] == ["rgb_array_list"]
        assert envs.metadata == original_metadata
    finally:
        wrapped.close()
