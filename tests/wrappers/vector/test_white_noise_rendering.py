"""Test suite for the vector AddWhiteNoise rendering wrapper."""

from __future__ import annotations

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import InvalidProbability
from gymnasium.vector import SyncVectorEnv
from gymnasium.vector.vector_env import AutoresetMode
from gymnasium.wrappers import AddWhiteNoise as SingleAddWhiteNoise
from gymnasium.wrappers.vector import AddWhiteNoise


class _DummyRenderEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, shape: tuple[int, int, int] = (8, 10, 3)):
        self.render_mode = "rgb_array"
        self.observation_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._frame = np.full(shape, 120, dtype=np.uint8)
        self._steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        self._steps = 0
        obs = self.np_random.random((1,), dtype=np.float32)
        return obs, {}

    def step(self, action: int):
        self._steps += 1
        obs = self.np_random.random((1,), dtype=np.float32)
        return obs, 1.0, self._steps >= 3, False, {}

    def render(self) -> np.ndarray:
        return self._frame.copy()


def _make_vec_env(
    num_envs: int = 3,
    autoreset_mode: AutoresetMode = AutoresetMode.NEXT_STEP,
) -> SyncVectorEnv:
    return SyncVectorEnv(
        [_DummyRenderEnv for _ in range(num_envs)],
        autoreset_mode=autoreset_mode,
    )


@pytest.mark.parametrize("prob", [-0.1, 1.0, 1.5])
def test_invalid_probability_raises(prob: float):
    envs = _make_vec_env()
    with pytest.raises(InvalidProbability):
        AddWhiteNoise(envs, probability_of_noise_per_pixel=prob)
    envs.close()


@pytest.mark.parametrize("is_noise_grayscale", [False, True])
@pytest.mark.parametrize("autoreset_mode", list(AutoresetMode))
def test_dtype_shape_and_single_env_equivalence(
    is_noise_grayscale: bool,
    autoreset_mode: AutoresetMode,
):
    """Vector AddWhiteNoise matches wrapping each sub-env individually."""
    kwargs = {
        "probability_of_noise_per_pixel": 0.5,
        "is_noise_grayscale": is_noise_grayscale,
    }
    vec_wrapped = AddWhiteNoise(
        _make_vec_env(num_envs=3, autoreset_mode=autoreset_mode), **kwargs
    )
    sub_wrapped = SyncVectorEnv(
        [lambda: SingleAddWhiteNoise(_DummyRenderEnv(), **kwargs) for _ in range(3)],
        autoreset_mode=autoreset_mode,
    )

    vec_obs, _ = vec_wrapped.reset(seed=123)
    sub_obs, _ = sub_wrapped.reset(seed=123)
    assert np.array_equal(vec_obs, sub_obs)

    vec_frames = vec_wrapped.render()
    sub_frames = sub_wrapped.render()
    assert isinstance(vec_frames, tuple)
    assert len(vec_frames) == 3
    for vf, sf in zip(vec_frames, sub_frames, strict=True):
        assert vf.dtype == np.uint8
        assert vf.shape == (8, 10, 3)
        assert np.array_equal(vf, sf)

    # Second render call advances per-env noise streams identically.
    for vf, sf in zip(vec_wrapped.render(), sub_wrapped.render(), strict=True):
        assert np.array_equal(vf, sf)

    vec_wrapped.close()
    sub_wrapped.close()


def test_zero_probability_preserves_frames():
    envs = AddWhiteNoise(_make_vec_env(num_envs=2), probability_of_noise_per_pixel=0.0)
    envs.reset(seed=7)
    for frame in envs.render():
        assert np.all(frame == 120)
    envs.close()


def test_rendering_does_not_change_seeded_rollout():
    """Calling render leaves the sub-envs' seeded RNG streams untouched."""

    def rollout(do_render: bool):
        envs = AddWhiteNoise(
            _make_vec_env(num_envs=2), probability_of_noise_per_pixel=0.3
        )
        obs_list = [envs.reset(seed=42)[0]]
        for _ in range(4):
            if do_render:
                envs.render()
            obs, *_ = envs.step(np.array([0, 1]))
            obs_list.append(obs)
        envs.close()
        return obs_list

    for a, b in zip(rollout(False), rollout(True), strict=True):
        assert np.array_equal(a, b)


def test_list_seed_and_reproducibility():
    envs = AddWhiteNoise(
        _make_vec_env(num_envs=3),
        probability_of_noise_per_pixel=0.5,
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
    envs = AddWhiteNoise(
        _make_vec_env(num_envs=3),
        probability_of_noise_per_pixel=0.5,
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
    envs = AddWhiteNoise(
        _make_vec_env(num_envs=2),
        probability_of_noise_per_pixel=0.5,
    )
    envs.reset(seed=5)
    before = [rng.bit_generator.state for rng in envs._noise_rngs]
    with pytest.raises(ValueError, match="length must match num_envs"):
        envs.reset(seed=[1, 2, 3])
    after = [rng.bit_generator.state for rng in envs._noise_rngs]
    assert before == after
    envs.close()


def test_record_constructor_args():
    envs = AddWhiteNoise(
        _make_vec_env(num_envs=2),
        probability_of_noise_per_pixel=0.25,
        is_noise_grayscale=True,
    )
    assert envs._saved_kwargs == {
        "probability_of_noise_per_pixel": 0.25,
        "is_noise_grayscale": True,
    }
    envs.close()
