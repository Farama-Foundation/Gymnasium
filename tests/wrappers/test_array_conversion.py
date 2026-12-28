"""Test suite for ArrayConversion wrapper."""

import importlib
import itertools
import pickle
from typing import Any, NamedTuple

import numpy as np
import pytest

import gymnasium

array_api_compat = pytest.importorskip("array_api_compat")
array_api_extra = pytest.importorskip("array_api_extra")

from array_api_compat import array_namespace, is_array_api_obj  # noqa: E402

from gymnasium.wrappers import (  # noqa: E402
    ArrayConversion,
    HumanRendering,
    RecordVideo,
)
from gymnasium.wrappers.array_conversion import (  # noqa: E402
    array_conversion,
    module_namespace,
)
from tests.testing_env import GenericTestEnv  # noqa: E402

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


def xp_data_equivalence(data_1, data_2) -> bool:
    """Return if two variables are equivalent that might contain ``torch.Tensor``."""
    if type(data_1) is type(data_2):
        if isinstance(data_1, dict):
            return data_1.keys() == data_2.keys() and all(
                xp_data_equivalence(data_1[k], data_2[k]) for k in data_1.keys()
            )
        elif isinstance(data_1, (tuple, list)):
            return len(data_1) == len(data_2) and all(
                xp_data_equivalence(o_1, o_2)
                for o_1, o_2 in zip(data_1, data_2, strict=True)
            )
        elif is_array_api_obj(data_1):
            xp = array_namespace(data_1)
            return xp.all(array_api_extra.isclose(data_1, data_2, atol=0.00001))
        else:
            return data_1 == data_2
    else:
        return False


class ExampleNamedTuple(NamedTuple):
    a: Any  # Array API compatible object. Does not have proper typing support yet.
    b: Any  # Same as a


def _supports_higher_precision(xp, low_type, high_type):
    """Check if an array module supports higher precision type."""
    return xp.result_type(low_type, high_type) == high_type


# When converting between array modules (source → target → source), we need to ensure that the
# precision used is supported by both modules. If either module only supports 32-bit types, we must
# use the lower precision to account for the conversion during the roundtrip.
def atleast_float32(source_xp, target_xp):
    """Return source_xp.float64 if both modules support it, otherwise source_xp.float32."""
    source_supports_64 = _supports_higher_precision(
        source_xp, source_xp.float32, source_xp.float64
    )
    target_supports_64 = _supports_higher_precision(
        target_xp, target_xp.float32, target_xp.float64
    )
    return (
        source_xp.float64
        if (source_supports_64 and target_supports_64)
        else source_xp.float32
    )


def atleast_int32(source_xp, target_xp):
    """Return source_xp.int64 if both modules support it, otherwise source_xp.int32."""
    source_supports_64 = _supports_higher_precision(
        source_xp, source_xp.int32, source_xp.int64
    )
    target_supports_64 = _supports_higher_precision(
        target_xp, target_xp.int32, target_xp.int64
    )
    return (
        source_xp.int64
        if (source_supports_64 and target_supports_64)
        else source_xp.int32
    )


def value_parametrization():
    for source_xp, target_xp in installed_modules_combinations:
        xp = module_namespace(source_xp)
        source_xp = module_namespace(source_xp)
        target_xp = module_namespace(target_xp)
        for value, expected_value in [
            (2, xp.asarray(2, dtype=atleast_int32(source_xp, target_xp))),
            (
                (3.0, 4),
                (
                    xp.asarray(3.0, dtype=atleast_float32(source_xp, target_xp)),
                    xp.asarray(4, dtype=atleast_int32(source_xp, target_xp)),
                ),
            ),
            (
                [3.0, 4],
                [
                    xp.asarray(3.0, dtype=atleast_float32(source_xp, target_xp)),
                    xp.asarray(4, dtype=atleast_int32(source_xp, target_xp)),
                ],
            ),
            (
                {
                    "a": 6.0,
                    "b": 7,
                },
                {
                    "a": xp.asarray(6.0, dtype=atleast_float32(source_xp, target_xp)),
                    "b": xp.asarray(7, dtype=atleast_int32(source_xp, target_xp)),
                },
            ),
            (xp.asarray(1.0, dtype=xp.float32), xp.asarray(1.0, dtype=xp.float32)),
            (xp.asarray(1.0, dtype=xp.uint8), xp.asarray(1.0, dtype=xp.uint8)),
            (xp.asarray([1, 2], dtype=xp.int32), xp.asarray([1, 2], dtype=xp.int32)),
            (
                xp.asarray([[1.0], [2.0]], dtype=xp.int32),
                xp.asarray([[1.0], [2.0]], dtype=xp.int32),
            ),
            (
                {
                    "a": (
                        1,
                        xp.asarray(2.0, dtype=xp.float32),
                        xp.asarray([3, 4], dtype=xp.int32),
                    ),
                    "b": {"c": 5},
                },
                {
                    "a": (
                        xp.asarray(1, dtype=atleast_int32(source_xp, target_xp)),
                        xp.asarray(2.0, dtype=xp.float32),
                        xp.asarray([3, 4], dtype=xp.int32),
                    ),
                    "b": {
                        "c": xp.asarray(5, dtype=atleast_int32(source_xp, target_xp))
                    },
                },
            ),
            (
                ExampleNamedTuple(
                    a=xp.asarray([1, 2], dtype=xp.int32),
                    b=xp.asarray([1.0, 2.0], dtype=xp.float32),
                ),
                ExampleNamedTuple(
                    a=xp.asarray([1, 2], dtype=xp.int32),
                    b=xp.asarray([1.0, 2.0], dtype=xp.float32),
                ),
            ),
            (None, None),
            ("", ""),
            ("task complete", "task complete"),
            (
                {
                    "labels": ["start", "end"],
                    "value": xp.asarray(2, dtype=atleast_int32(source_xp, target_xp)),
                },
                {
                    "labels": ["start", "end"],
                    "value": xp.asarray(2, dtype=atleast_int32(source_xp, target_xp)),
                },
            ),
        ]:
            yield (source_xp, target_xp, value, expected_value)


@pytest.mark.parametrize(
    "source_xp,target_xp,value,expected_value", value_parametrization()
)
def test_roundtripping(source_xp, target_xp, value, expected_value):
    """Test roundtripping between different Array API compatible frameworks."""
    roundtripped_value = array_conversion(
        array_conversion(value, xp=target_xp), xp=source_xp
    )
    assert xp_data_equivalence(roundtripped_value, expected_value)


@pytest.mark.parametrize("env_xp, target_xp", installed_modules_combinations)
def test_array_conversion_wrapper(env_xp, target_xp):
    # Define reset and step functions without partial to avoid pickling issues

    def reset_func(self, seed=None, options=None):
        """A generic array API reset function."""
        return env_xp.asarray([1.0, 2.0, 3.0]), {"data": env_xp.asarray([1, 2, 3])}

    def step_func(self, action):
        """A generic array API step function."""
        assert isinstance(action, type(env_xp.zeros(1)))
        return (
            env_xp.asarray([1, 2, 3]),
            env_xp.asarray(5.0),
            env_xp.asarray(True),
            env_xp.asarray(False),
            {"data": env_xp.asarray([1.0, 2.0])},
        )

    env = GenericTestEnv(reset_func=reset_func, step_func=step_func)

    # Check that the reset and step for env_xp environment are as expected
    obs, info = env.reset()
    # env_xp is automatically converted to the compatible namespace by array_namespace, so we need
    # to check against the compatible namespace of env_xp in array_api_compat
    env_xp_compat = module_namespace(env_xp)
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
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert isinstance(info, dict) and array_namespace(info["data"]) is target_xp_compat

    # Check that the wrapped environment can render. This implicitly returns None and requires  a
    # None -> None conversion
    wrapped_env.render()

    # Test that the wrapped environment can be pickled
    env = gymnasium.make("CartPole-v1", disable_env_checker=True)
    wrapped_env = ArrayConversion(env, env_xp=env_xp, target_xp=target_xp)
    pkl = pickle.dumps(wrapped_env)
    pickle.loads(pkl)


@pytest.mark.parametrize("env_xp,target_xp", installed_modules_combinations)
def test_array_conversion_string_options_and_info(env_xp, target_xp):
    """Preserve text alongside arrays in reset options and returned info."""
    options = {"task": "reach goal", "metadata": {"label": "target"}}

    def reset_func(self, seed=None, options=None):
        assert options == {"task": "reach goal", "metadata": {"label": "target"}}
        return env_xp.asarray([1.0]), {"task": options["task"]}

    def step_func(self, action):
        return env_xp.asarray([2.0]), 1.0, False, False, {"status": ["", "done"]}

    env = ArrayConversion(
        GenericTestEnv(reset_func=reset_func, step_func=step_func),
        env_xp=env_xp,
        target_xp=target_xp,
    )
    obs, info = env.reset(options=options)
    assert array_namespace(obs) is module_namespace(target_xp)
    assert info == {"task": "reach goal"}
    assert options == {"task": "reach goal", "metadata": {"label": "target"}}

    obs, _, _, _, info = env.step(target_xp.asarray([0.0]))
    assert array_namespace(obs) is module_namespace(target_xp)
    assert info == {"status": ["", "done"]}
    env.close()


@pytest.mark.parametrize("target_xp", installed_modules)
def test_array_conversion_ansi_render(target_xp):
    """Keep a real environment's ANSI rendering instead of a generator repr."""
    with gymnasium.make("FrozenLake-v1", render_mode="ansi") as env:
        wrapped_env = ArrayConversion(env, env_xp=np, target_xp=target_xp)
        wrapped_env.reset(seed=123)
        expected = env.render()
        assert isinstance(expected, str) and "S" in expected
        assert wrapped_env.render() == expected


@pytest.mark.parametrize("target_xp", installed_modules)
def test_array_conversion_rgb_array_render(target_xp):
    """Frames are converted to the target framework, like observations."""
    with gymnasium.make("CartPole-v1", render_mode="rgb_array") as env:
        wrapped_env = ArrayConversion(env, env_xp=np, target_xp=target_xp)
        wrapped_env.reset(seed=123)
        frame = wrapped_env.render()
        assert array_namespace(frame) is module_namespace(target_xp)
        assert np.array_equal(array_conversion(frame, xp=np), env.render())


@pytest.mark.parametrize("target_xp", installed_modules)
@pytest.mark.parametrize("writeable", [True, False])
def test_array_conversion_flipped_array(target_xp, writeable):
    """Arrays with negative strides, such as MuJoCo's rendered frames, can be converted."""
    value = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)[::-1]
    value.flags.writeable = writeable
    converted = array_conversion(value, xp=module_namespace(target_xp))
    assert array_namespace(converted) is module_namespace(target_xp)
    assert np.array_equal(array_conversion(converted, xp=np), value)


@pytest.mark.parametrize("target_xp", installed_modules)
@pytest.mark.parametrize("render_mode", ["rgb_array", "rgb_array_list"])
def test_array_conversion_rendering_wrappers(target_xp, render_mode, tmp_path):
    """`RecordVideo` and `HumanRendering` accept frames of any framework."""
    pytest.importorskip("moviepy")
    pytest.importorskip("pygame")

    env = gymnasium.make("CartPole-v1", render_mode=render_mode)
    env = ArrayConversion(env, env_xp=np, target_xp=target_xp)
    env = RecordVideo(env, str(tmp_path), episode_trigger=lambda _: True)
    env.reset(seed=123)
    env.step(target_xp.asarray(0))
    assert len(env.recorded_frames) == 2
    # In list mode, `RecordVideo.render` also records the frames that it returns
    frames = env.render()
    assert all(isinstance(frame, np.ndarray) for frame in env.recorded_frames)
    frame = frames[-1] if render_mode == "rgb_array_list" else frames
    assert array_namespace(frame) is module_namespace(target_xp)
    env.close()
    assert [path.name for path in tmp_path.iterdir()] == ["rl-video-episode-0.mp4"]

    env = gymnasium.make("CartPole-v1", render_mode=render_mode)
    env = HumanRendering(ArrayConversion(env, env_xp=np, target_xp=target_xp))
    env.reset(seed=123)
    env.step(target_xp.asarray(0))
    env.close()
