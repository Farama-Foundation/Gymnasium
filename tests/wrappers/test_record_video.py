"""Test suite for RecordVideo wrapper."""

import gc
import os
import shutil
import weakref

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.envs.registration import EnvSpec
from gymnasium.wrappers import RecordVideo, RenderCollection


class ReusableFrameEnv(gym.Env):
    """Return one mutable RGB array for every render call."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}
    render_mode = "rgb_array"
    observation_space = gym.spaces.Discrete(10)
    action_space = gym.spaces.Discrete(1)

    def __init__(self, transposed):
        """Optionally expose a non-contiguous view of the reusable buffer."""
        self.frame = np.zeros((4, 6, 3), dtype=np.uint8)
        self.transposed = transposed
        self.count = 0

    def reset(self, *, seed=None, options=None):
        """Restart the counter without replacing the render buffer."""
        super().reset(seed=seed)
        self.count = 0
        return self.count, {}

    def step(self, action):
        """Advance the frame's value."""
        self.count += 1
        return self.count, 0.0, False, False, {}

    def render(self):
        """Update and return the same array, or a view of it."""
        self.frame.fill(self.count)
        return self.frame.transpose(1, 0, 2) if self.transposed else self.frame


@pytest.mark.parametrize("collected", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_record_video_preserves_reused_frames(tmp_path, collected, transposed):
    env = ReusableFrameEnv(transposed)
    wrapped = RenderCollection(env) if collected else env
    recorder = RecordVideo(wrapped, str(tmp_path / "videos"))
    try:
        recorder.reset(seed=123)
        recorder.step(0)
        recorder.step(0)
        env.frame.fill(99)
        assert len(recorder.recorded_frames) == 3
        for count, frame in enumerate(recorder.recorded_frames):
            np.testing.assert_array_equal(frame, np.full(frame.shape, count, np.uint8))
            assert not np.shares_memory(frame, env.frame)
    finally:
        recorder.close()


@pytest.mark.parametrize("pop_frames", [False, True])
def test_record_video_preserves_frames_returned_to_caller(tmp_path, pop_frames):
    env = RenderCollection(
        gym.make("CartPole-v1", render_mode="rgb_array"), pop_frames=pop_frames
    )
    recorder = RecordVideo(env, str(tmp_path / "videos"))
    try:
        recorder.reset(seed=123)
        recorder.step(0)
        returned = recorder.render()
        expected = [frame.copy() for frame in recorder.recorded_frames]
        assert returned
        for frame in returned:
            frame.fill(0)
        for frame, snapshot in zip(recorder.recorded_frames, expected, strict=True):
            np.testing.assert_array_equal(frame, snapshot)
    finally:
        recorder.close()


def test_video_folder_and_filenames(
    video_folder="custom_video_folder", name_prefix="video-prefix"
):
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=video_folder,
        name_prefix=name_prefix,
        episode_trigger=lambda x: x in [1, 4],
        step_trigger=lambda x: x in [0, 25],
    )

    env.reset(seed=123)
    env.action_space.seed(123)
    for _ in range(100):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    env.close()

    assert os.path.isdir(video_folder)
    mp4_files = {file for file in os.listdir(video_folder) if file.endswith(".mp4")}
    shutil.rmtree(video_folder)
    assert mp4_files == {
        "video-prefix-step-0.mp4",  # step triggers
        "video-prefix-step-25.mp4",
        "video-prefix-episode-1.mp4",  # episode triggers
        "video-prefix-episode-4.mp4",
    }


@pytest.mark.parametrize("episodic_trigger", [None, lambda x: x in [0, 3, 5, 10, 12]])
def test_episodic_trigger(episodic_trigger):
    """Test RecordVideo using the default episode trigger."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(env, "videos", episode_trigger=episodic_trigger)

    env.reset()
    episode_count = 0
    for _ in range(199):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
            episode_count += 1
    env.close()

    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    assert env.episode_trigger is not None
    assert len(mp4_files) == sum(
        env.episode_trigger(i) for i in range(episode_count + 1)
    )
    shutil.rmtree("videos")


def test_step_trigger():
    """Test RecordVideo defining step trigger function."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(env, "videos", step_trigger=lambda x: x % 100 == 0)
    env.reset()
    for _ in range(199):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    env.close()
    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    shutil.rmtree("videos")
    assert len(mp4_files) == 2


def test_both_episodic_and_step_trigger():
    """Test RecordVideo defining both step and episode trigger functions."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        env,
        "videos",
        step_trigger=lambda x: x == 100,
        episode_trigger=lambda x: x == 0 or x == 3,
    )
    # episode reset time steps: 0, 18, 44, 55, 80, 103, 117, 143, 173, 191
    # steps recorded: 0-18, 55-80, 100-103

    env.reset(seed=123)
    env.action_space.seed(123)
    for _ in range(199):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    env.close()

    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    shutil.rmtree("videos")
    assert len(mp4_files) == 3


def test_video_length(video_length: int = 10):
    """Test if argument video_length of RecordVideo works properly."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        env, "videos", step_trigger=lambda x: x == 0, video_length=video_length
    )

    env.reset(seed=123)
    env.action_space.seed(123)
    for _ in range(video_length):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            break

    # check that the environment is still recording then take a step to take the number of steps > video length
    assert env.recording
    env.step(env.action_space.sample())
    assert not env.recording
    env.close()

    # check that only one video is recorded
    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    assert len(mp4_files) == 1
    shutil.rmtree("videos")


def test_with_rgb_array_list(n_steps: int = 10):
    """Test if `env.render` works with RenderCollection and RecordVideo."""
    # fyi, can't work as a `pytest.mark.parameterize`
    env = RecordVideo(
        RenderCollection(gym.make("CartPole-v1", render_mode="rgb_array")), "videos"
    )
    env.reset(seed=123)
    env.action_space.seed(123)
    for _ in range(n_steps):
        env.step(env.action_space.sample())

    render_out = env.render()
    assert isinstance(render_out, list)
    assert len(render_out) == n_steps + 1
    assert all(isinstance(render, np.ndarray) for render in render_out)
    assert all(render.ndim == 3 for render in render_out)

    render_out = env.render()
    assert isinstance(render_out, list)
    assert len(render_out) == 0

    env.close()
    shutil.rmtree("videos")

    # Test in reverse order
    env = RenderCollection(
        RecordVideo(gym.make("CartPole-v1", render_mode="rgb_array"), "videos")
    )
    env.reset(seed=123)
    env.action_space.seed(123)
    for _ in range(n_steps):
        env.step(env.action_space.sample())

    render_out = env.render()
    assert isinstance(render_out, list)
    assert len(render_out) == n_steps + 1
    assert all(isinstance(render, np.ndarray) for render in render_out)
    assert all(render.ndim == 3 for render in render_out)

    render_out = env.render()
    assert isinstance(render_out, list)
    assert len(render_out) == 0

    env.close()
    shutil.rmtree("videos")


def test_incompatible_render_mode():
    """Construction with a render mode that yields no image fails cleanly.

    The message used to be split across two arguments of `ValueError`, so
    `str(e)` printed a tuple and the sentence telling the user what to do
    arrived quoted inside it. `__del__` then ran on the half-built wrapper and
    raised an AttributeError of its own, which Python reports as an ignored
    exception on top of the real one.
    """
    env = gym.make("CartPole-v1")  # render_mode is None

    with pytest.raises(ValueError) as exc_info:
        RecordVideo(env, "videos")

    assert len(exc_info.value.args) == 1
    assert "such as rgb_array" in str(exc_info.value)

    env.close()

    # `__del__` on a wrapper whose `__init__` never reached `recorded_frames`.
    RecordVideo.__new__(RecordVideo).__del__()


def test_frames_freed_after_recording(tmp_path):
    """Tests that saving a video frees its frames without relying on the garbage collector."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(env, str(tmp_path), episode_trigger=lambda _: True)

    gc.collect()
    gc.disable()
    try:
        env.reset(seed=123)
        env.step(env.action_space.sample())
        frames = [weakref.ref(frame) for frame in env.recorded_frames]
        assert len(frames) == 2

        env.stop_recording()
        assert all(frame() is None for frame in frames)
    finally:
        gc.enable()
        env.close()


def test_spec_json(tmp_path):
    """Tests that a ``RecordVideo`` environment can be recreated from its spec serialised to json."""
    env = RecordVideo(gym.make("CartPole-v1", render_mode="rgb_array"), str(tmp_path))

    recreated_env = gym.make(EnvSpec.from_json(env.spec.to_json()))
    assert isinstance(recreated_env, RecordVideo)
    assert recreated_env.spec == env.spec

    env.close()
    recreated_env.close()
