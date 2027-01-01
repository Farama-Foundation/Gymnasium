"""Test suite for the vector ObstructView rendering wrapper."""

from __future__ import annotations

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from gymnasium.vector.vector_env import AutoresetMode
from gymnasium.wrappers import ObstructView as SingleObstructView
from gymnasium.wrappers.vector import ObstructView


class _DummyRenderEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        shape: tuple[int, int, int] = (12, 16, 3),
        max_steps: int = 3,
    ):
        self.render_mode = "rgb_array"
        self.observation_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._frame = np.full(shape, 120, dtype=np.uint8)
        self._max_steps = max_steps
        self._steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        self._steps = 0
        obs = self.np_random.random((1,), dtype=np.float32)
        return obs, {}

    def step(self, action: int):
        self._steps += 1
        obs = self.np_random.random((1,), dtype=np.float32)
        return obs, 1.0, self._steps >= self._max_steps, False, {}

    def render(self) -> np.ndarray:
        return self._frame.copy()


def _make_dummy_env(max_steps: int = 3) -> _DummyRenderEnv:
    return _DummyRenderEnv(max_steps=max_steps)


def _make_vec_env(
    num_envs: int = 3,
    autoreset_mode: AutoresetMode = AutoresetMode.NEXT_STEP,
) -> SyncVectorEnv:
    return SyncVectorEnv(
        [lambda s=3 + i: _make_dummy_env(max_steps=s) for i in range(num_envs)],
        autoreset_mode=autoreset_mode,
    )


@pytest.mark.parametrize("ratio", [-0.1, 1.0, 1.5])
def test_invalid_obstructed_pixels_ratio_raises(ratio: float):
    envs = _make_vec_env()
    with pytest.raises(ValueError, match="obstructed_pixels_ratio"):
        ObstructView(envs, obstructed_pixels_ratio=ratio, obstruction_width=4)
    envs.close()


@pytest.mark.parametrize("width", [0, -1, -10])
def test_invalid_obstruction_width_raises(width: int):
    envs = _make_vec_env()
    with pytest.raises(ValueError, match="obstruction_width"):
        ObstructView(envs, obstructed_pixels_ratio=0.5, obstruction_width=width)
    envs.close()


@pytest.mark.parametrize("is_noise_grayscale", [False, True])
@pytest.mark.parametrize("obstruction_width", [1, 4, 5])
@pytest.mark.parametrize("autoreset_mode", list(AutoresetMode))
def test_dtype_shape_and_single_env_equivalence(
    is_noise_grayscale: bool,
    obstruction_width: int,
    autoreset_mode: AutoresetMode,
):
    """Vector ObstructView matches wrapping each sub-env individually across autoreset modes."""
    kwargs = {
        "obstructed_pixels_ratio": 0.5,
        "obstruction_width": obstruction_width,
        "is_noise_grayscale": is_noise_grayscale,
    }
    vec_wrapped = ObstructView(
        _make_vec_env(num_envs=3, autoreset_mode=autoreset_mode), **kwargs
    )
    sub_wrapped = SyncVectorEnv(
        [
            lambda s=3 + i: SingleObstructView(_make_dummy_env(max_steps=s), **kwargs)
            for i in range(3)
        ],
        autoreset_mode=autoreset_mode,
    )

    vec_obs, _ = vec_wrapped.reset(seed=123)
    sub_obs, _ = sub_wrapped.reset(seed=123)
    assert np.array_equal(vec_obs, sub_obs)

    for _ in range(8):
        vec_frames = vec_wrapped.render()
        sub_frames = sub_wrapped.render()
        assert isinstance(vec_frames, tuple)
        assert len(vec_frames) == 3
        for vf, sf in zip(vec_frames, sub_frames, strict=True):
            assert vf.dtype == np.uint8
            assert vf.shape == (12, 16, 3)
            assert np.array_equal(vf, sf)

        actions = np.array([0, 1, 0])
        vec_step = vec_wrapped.step(actions)
        sub_step = sub_wrapped.step(actions)
        assert np.array_equal(vec_step[0], sub_step[0])

        if autoreset_mode == AutoresetMode.DISABLED:
            dones = np.logical_or(vec_step[2], vec_step[3])
            if np.any(dones):
                vec_wrapped.reset(options={"reset_mask": dones})
                sub_wrapped.reset(options={"reset_mask": dones})

    vec_wrapped.close()
    sub_wrapped.close()


def test_zero_ratio_preserves_frames():
    envs = ObstructView(
        _make_vec_env(num_envs=2),
        obstructed_pixels_ratio=0.0,
        obstruction_width=4,
    )
    envs.reset(seed=7)
    for frame in envs.render():
        assert np.all(frame == 120)
    envs.close()


def test_rendering_does_not_change_seeded_rollout():
    """Calling render leaves the sub-envs' seeded RNG streams untouched."""

    def rollout(do_render: bool):
        envs = ObstructView(
            _make_vec_env(num_envs=2),
            obstructed_pixels_ratio=0.5,
            obstruction_width=4,
        )
        obs_list = [envs.reset(seed=42)[0]]
        for _ in range(5):
            if do_render:
                envs.render()
            obs, *_ = envs.step(np.array([0, 1]))
            obs_list.append(obs)
        envs.close()
        return obs_list

    for a, b in zip(rollout(False), rollout(True), strict=True):
        assert np.array_equal(a, b)


def test_list_seed_and_reproducibility():
    envs = ObstructView(
        _make_vec_env(num_envs=3),
        obstructed_pixels_ratio=0.5,
        obstruction_width=4,
        is_noise_grayscale=True,
    )
    envs.reset(seed=[10, 20, 30])
    first = envs.render()
    envs.reset(seed=[10, None, 30])
    second = envs.render()

    assert np.array_equal(first[0], second[0])
    assert not np.array_equal(first[1], second[1])
    assert np.array_equal(first[2], second[2])
    envs.close()


def test_partial_reset_mask_reseeds_only_masked_envs():
    envs = ObstructView(
        _make_vec_env(num_envs=3),
        obstructed_pixels_ratio=0.5,
        obstruction_width=4,
    )
    envs.reset(seed=100)
    first = envs.render()

    envs.reset(seed=100, options={"reset_mask": np.array([True, False, False])})
    second = envs.render()

    assert np.array_equal(first[0], second[0])
    assert not np.array_equal(first[1], second[1])
    assert not np.array_equal(first[2], second[2])
    envs.close()


def test_invalid_seed_length_does_not_reseed():
    envs = ObstructView(
        _make_vec_env(num_envs=2),
        obstructed_pixels_ratio=0.5,
        obstruction_width=4,
    )
    envs.reset(seed=5)
    before = [rng.bit_generator.state for rng in envs._noise_rngs]
    with pytest.raises(ValueError, match="length must match num_envs"):
        envs.reset(seed=[1, 2, 3])
    after = [rng.bit_generator.state for rng in envs._noise_rngs]
    assert before == after
    envs.close()


def test_record_constructor_args():
    envs = ObstructView(
        _make_vec_env(num_envs=2),
        obstructed_pixels_ratio=0.25,
        obstruction_width=3,
        is_noise_grayscale=True,
    )
    assert envs._saved_kwargs == {
        "obstructed_pixels_ratio": 0.25,
        "obstruction_width": 3,
        "is_noise_grayscale": True,
    }
    envs.close()


def test_async_vector_env():
    envs = ObstructView(
        AsyncVectorEnv([_make_dummy_env, _make_dummy_env]),
        obstructed_pixels_ratio=0.5,
        obstruction_width=4,
    )
    envs.reset(seed=123)
    frames = envs.render()
    assert isinstance(frames, tuple)
    assert len(frames) == 2
    for frame in frames:
        assert frame.dtype == np.uint8
        assert frame.shape == (12, 16, 3)
        assert not np.all(frame == 120)
    envs.close()
