"""Test suite for vector ArrayConversion wrapper."""

import importlib
import itertools
from functools import partial

import numpy as np
import pytest

import gymnasium as gym
from tests.testing_env import GenericTestVectorEnv

array_api_compat = pytest.importorskip("array_api_compat")
from array_api_compat import array_namespace  # noqa: E402

from gymnasium.wrappers.array_conversion import (  # noqa: E402
    array_conversion,
    module_namespace,
)
from gymnasium.wrappers.vector import (  # noqa: E402
    ArrayConversion,
    HumanRendering,
    RecordVideo,
)

# Define available modules
installed_modules = []
array_api_modules = [
    "numpy",
    "jax.numpy",
    "torch",
    "cupy",
    "dask.array",
    "sparse",
    "array_api_strict",
]
for module in array_api_modules:
    try:
        installed_modules.append(importlib.import_module(module))
    except ImportError:
        pass  # Modules that are not installed are skipped

installed_modules_combinations = list(itertools.permutations(installed_modules, 2))


def create_vector_env(env_xp):
    _reset_func = partial(reset_func, num_envs=3, xp=env_xp)
    _step_func = partial(step_func, num_envs=3, xp=env_xp)
    return GenericTestVectorEnv(reset_func=_reset_func, step_func=_step_func)


def reset_func(self, seed=None, options=None, num_envs: int = 1, xp=np):
    return xp.asarray([[1.0, 2.0, 3.0] * num_envs]), {
        "data": xp.asarray([[1, 2, 3] * num_envs])
    }


def step_func(self, action, num_envs: int = 1, xp=np):
    assert isinstance(action, type(xp.zeros(1)))
    return (
        xp.asarray([[1, 2, 3] * num_envs]),
        xp.asarray([5.0] * num_envs),
        xp.asarray([False] * num_envs),
        xp.asarray([False] * num_envs),
        {"data": xp.asarray([[1.0, 2.0] * num_envs])},
    )


@pytest.mark.parametrize("env_xp, target_xp", installed_modules_combinations)
def test_array_conversion_wrapper(env_xp, target_xp):
    env_xp_compat = module_namespace(env_xp)
    env = create_vector_env(env_xp_compat)

    # NumPy's "bool" type was deprecated in 1.20 and restored in 2.0, but "bool_" is always valid
    target_xp_bool = getattr(target_xp, "bool", None) or target_xp.bool_

    # Check that the reset and step for env_xp environment are as expected
    obs, info = env.reset()
    # env_xp is automatically converted to the compatible namespace by array_namespace, so we need
    # to check against the compatible namespace of env_xp in array_api_compat
    assert array_namespace(obs) is env_xp_compat
    assert isinstance(info, dict) and array_namespace(info["data"]) is env_xp_compat

    obs, reward, terminated, truncated, info = env.step(env_xp_compat.asarray([1, 2]))
    assert array_namespace(obs) is env_xp_compat
    assert array_namespace(reward) is env_xp_compat
    assert array_namespace(terminated) is env_xp_compat
    assert array_namespace(truncated) is env_xp_compat
    assert isinstance(info, dict) and array_namespace(info["data"]) is env_xp_compat

    # Check that the wrapped version is correct.
    target_xp_compat = module_namespace(target_xp)
    wrapped_env = ArrayConversion(env, env_xp=env_xp, target_xp=target_xp)
    obs, info = wrapped_env.reset()
    assert array_namespace(obs) is target_xp_compat
    assert isinstance(info, dict) and array_namespace(info["data"]) is target_xp_compat

    action = target_xp.asarray([1, 2], dtype=target_xp.int32)
    obs, reward, terminated, truncated, info = wrapped_env.step(action)
    assert array_namespace(obs) is target_xp_compat
    assert array_namespace(reward) is target_xp_compat
    assert array_namespace(terminated) is target_xp_compat
    assert terminated.dtype == target_xp_bool
    assert array_namespace(truncated) is target_xp_compat
    assert truncated.dtype == target_xp_bool
    assert isinstance(info, dict) and array_namespace(info["data"]) is target_xp_compat

    # Check that the wrapped environment can render. This implicitly returns None and requires  a
    # None -> None conversion
    wrapped_env.render()


@pytest.mark.parametrize("wrapper_str", ["JaxToNumpy", "JaxToTorch", "NumpyToTorch"])
def test_specialized_wrappers(wrapper_str: str):
    # Imports need to happen inside the function to avoid loading dependencies that may not be
    # installed (i.e. jax and torch)
    if wrapper_str == "JaxToNumpy":
        jax = pytest.importorskip("jax")
        from gymnasium.wrappers.vector import JaxToNumpy

        env_xp, target_xp = jax.numpy, np
        wrapper = JaxToNumpy
    elif wrapper_str == "JaxToTorch":
        jax = pytest.importorskip("jax")
        torch = pytest.importorskip("torch")
        from gymnasium.wrappers.vector import JaxToTorch

        env_xp, target_xp = jax.numpy, torch
        wrapper = JaxToTorch
    elif wrapper_str == "NumpyToTorch":
        torch = pytest.importorskip("torch")
        from gymnasium.wrappers.vector import NumpyToTorch

        env_xp, target_xp = np, torch
        wrapper = NumpyToTorch
    else:
        raise TypeError(f"Unknown specialized conversion wrapper {wrapper_str}")
    env_xp_compat = module_namespace(env_xp)
    target_xp_compat = module_namespace(target_xp)

    # NumPy's "bool" type was deprecated in 1.20 and restored in 2.0, but "bool_" is always valid
    target_xp_bool = getattr(
        target_xp,
        "bool_" if wrapper_str.endswith("Numpy") else "bool",
    )

    # The unwrapped test env sanity check is already covered by test_array_conversion_wrapper for
    # all known frameworks, including the specialized ones.
    env = create_vector_env(env_xp_compat)

    # Check that the wrapped version is correct.
    wrapped_env = wrapper(env)
    obs, info = wrapped_env.reset()
    assert array_namespace(obs) is target_xp_compat
    assert isinstance(info, dict) and array_namespace(info["data"]) is target_xp_compat

    action = target_xp.asarray([1, 2], dtype=target_xp.int32)
    obs, reward, terminated, truncated, info = wrapped_env.step(action)
    assert array_namespace(obs) is target_xp_compat
    assert array_namespace(reward) is target_xp_compat
    assert array_namespace(terminated) is target_xp_compat
    assert terminated.dtype == target_xp_bool
    assert array_namespace(truncated) is target_xp_compat
    assert truncated.dtype == target_xp_bool
    assert isinstance(info, dict) and array_namespace(info["data"]) is target_xp_compat

    # Check that the wrapped environment can render. This implicitly returns None and requires a
    # None -> None conversion
    wrapped_env.render()


@pytest.mark.parametrize("target_xp", installed_modules)
def test_array_conversion_render(target_xp):
    """Each sub-environment's frame is converted to the target framework."""
    envs = gym.make_vec("CartPole-v1", num_envs=2, render_mode="rgb_array")
    wrapped_envs = ArrayConversion(envs, env_xp=np, target_xp=target_xp)
    wrapped_envs.reset(seed=123)
    frames = wrapped_envs.render()
    assert len(frames) == 2
    for frame, expected in zip(frames, envs.render(), strict=True):
        assert array_namespace(frame) is module_namespace(target_xp)
        assert np.array_equal(array_conversion(frame, xp=np), expected)
    wrapped_envs.close()


@pytest.mark.parametrize("target_xp", installed_modules)
def test_array_conversion_rendering_wrappers(target_xp, tmp_path):
    """`RecordVideo` and `HumanRendering` accept frames of any framework."""
    pytest.importorskip("moviepy")
    pytest.importorskip("pygame")
    pytest.importorskip("cv2")

    def make_envs():
        envs = gym.make_vec("CartPole-v1", num_envs=2, render_mode="rgb_array")
        return ArrayConversion(envs, env_xp=np, target_xp=target_xp)

    envs = RecordVideo(make_envs(), str(tmp_path), episode_trigger=lambda _: True)
    envs.reset(seed=123)
    envs.step(target_xp.asarray([0, 1]))
    assert len(envs.recorded_frames) == 2
    envs.close()
    assert [path.name for path in tmp_path.iterdir()] == ["rl-video-episode-0.mp4"]

    envs = HumanRendering(make_envs())
    envs.reset(seed=123)
    envs.step(target_xp.asarray([0, 1]))
    envs.close()
