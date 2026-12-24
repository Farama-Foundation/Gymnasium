"""Test suite for RecordVideo wrapper."""

import gc
import os
import shutil
import weakref

import numpy as np
import pytest

import gymnasium as gym
from gymnasium.vector import AutoresetMode
from gymnasium.wrappers.vector import RecordVideo


@pytest.mark.parametrize("autoreset_mode", list(gym.vector.AutoresetMode.__iter__()))
def test_video_folder_and_filenames(
    autoreset_mode: gym.vector.AutoresetMode,
    video_folder: str = "custom_video_folder",
    name_prefix: str = "video-prefix",
    n_envs: int = 10,
):
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=n_envs,
        render_mode="rgb_array",
        vectorization_mode=gym.VectorizeMode.SYNC,
        vector_kwargs={"autoreset_mode": autoreset_mode},
    )
    envs = RecordVideo(
        envs,
        video_folder=video_folder,
        name_prefix=name_prefix,
        episode_trigger=lambda x: x in [1, 4],
        step_trigger=lambda x: x in [0, 30],
        video_aspect_ratio=(1, 1),
    )

    envs.reset(seed=123)
    envs.action_space.seed(123)
    for _ in range(150):
        actions = envs.action_space.sample()
        _, _, terminations, truncations, _ = envs.step(actions)

        autoresets = np.logical_or(terminations, truncations)
        if autoreset_mode == AutoresetMode.DISABLED and np.any(autoresets):
            envs.reset(options={"reset_mask": autoresets})

    envs.close()

    assert os.path.isdir(video_folder)
    mp4_files = {file for file in os.listdir(video_folder) if file.endswith(".mp4")}
    shutil.rmtree(video_folder)
    assert mp4_files == {
        "video-prefix-step-0.mp4",  # step triggers
        "video-prefix-step-30.mp4",
        "video-prefix-episode-1.mp4",  # episode triggers
        "video-prefix-episode-4.mp4",
    }


@pytest.mark.parametrize("autoreset_mode", list(gym.vector.AutoresetMode.__iter__()))
@pytest.mark.parametrize("episodic_trigger", [None, lambda x: x in [0, 3, 5, 10, 12]])
def test_episodic_trigger(autoreset_mode, episodic_trigger, n_envs=10):
    """Test RecordVideo using the default episode trigger."""
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=n_envs,
        render_mode="rgb_array",
        vectorization_mode=gym.VectorizeMode.SYNC,
        vector_kwargs={"autoreset_mode": autoreset_mode},
    )
    envs = RecordVideo(
        envs,
        "videos",
        episode_trigger=episodic_trigger,
        video_aspect_ratio=(1, 1),
    )
    envs.reset(seed=123)
    envs.action_space.seed(123)
    episode_count = 0
    for _ in range(199):
        action = envs.action_space.sample()
        _, _, terminations, truncations, _ = envs.step(action)
        if terminations[0] or truncations[0]:
            episode_count += 1

        autoresets = np.logical_or(terminations, truncations)
        if autoreset_mode == AutoresetMode.DISABLED and np.any(autoresets):
            envs.reset(options={"reset_mask": autoresets})
    envs.close()

    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    shutil.rmtree("videos")
    assert envs.episode_trigger is not None
    assert len(mp4_files) == sum(
        envs.episode_trigger(i) for i in range(episode_count + 1)
    )


@pytest.mark.parametrize("autoreset_mode", list(gym.vector.AutoresetMode.__iter__()))
def test_step_trigger(autoreset_mode, n_envs=10):
    """Test RecordVideo defining step trigger function."""
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=n_envs,
        render_mode="rgb_array",
        vectorization_mode=gym.VectorizeMode.SYNC,
        vector_kwargs={"autoreset_mode": autoreset_mode},
    )
    envs = RecordVideo(
        envs,
        "videos",
        step_trigger=lambda x: x % 100 == 0,
        video_aspect_ratio=(1, 1),
    )
    envs.reset(seed=123)
    envs.action_space.seed(123)
    for _ in range(199):
        action = envs.action_space.sample()
        _, _, terminations, truncations, _ = envs.step(action)

        autoresets = np.logical_or(terminations, truncations)
        if autoreset_mode == AutoresetMode.DISABLED and np.any(autoresets):
            envs.reset(options={"reset_mask": autoresets})

    envs.close()
    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    shutil.rmtree("videos")
    assert len(mp4_files) == 2


@pytest.mark.parametrize("autoreset_mode", list(gym.vector.AutoresetMode.__iter__()))
def test_both_episodic_and_step_trigger(autoreset_mode, n_envs=10):
    """Test RecordVideo defining both step and episode trigger functions."""
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=n_envs,
        render_mode="rgb_array",
        vectorization_mode=gym.VectorizeMode.SYNC,
        vector_kwargs={"autoreset_mode": autoreset_mode},
    )
    envs = RecordVideo(
        envs,
        "videos",
        step_trigger=lambda x: x == 100,
        episode_trigger=lambda x: x == 0 or x == 3,
        video_aspect_ratio=(1, 1),
    )

    envs.reset(seed=123)
    envs.action_space.seed(123)
    for _ in range(199):
        action = envs.action_space.sample()
        _, _, terminations, truncations, _ = envs.step(action)

        autoresets = np.logical_or(terminations, truncations)
        if autoreset_mode == AutoresetMode.DISABLED and np.any(autoresets):
            envs.reset(options={"reset_mask": autoresets})
    envs.close()

    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    shutil.rmtree("videos")
    assert len(mp4_files) == 3


@pytest.mark.parametrize("autoreset_mode", list(gym.vector.AutoresetMode.__iter__()))
def test_video_length(autoreset_mode, video_length: int = 10, n_envs=10):
    """Test if argument video_length of RecordVideo works properly."""
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=n_envs,
        render_mode="rgb_array",
        vectorization_mode=gym.VectorizeMode.SYNC,
        vector_kwargs={"autoreset_mode": autoreset_mode},
    )
    envs = RecordVideo(
        envs,
        "videos",
        step_trigger=lambda x: x == 0,
        video_length=video_length,
        video_aspect_ratio=(1, 1),
    )

    envs.reset(seed=123)
    envs.action_space.seed(123)
    for _ in range(video_length):
        _, _, terminations, truncations, _ = envs.step(envs.action_space.sample())

        if terminations[0] or truncations[0]:
            break

        autoresets = np.logical_or(terminations, truncations)
        if autoreset_mode == AutoresetMode.DISABLED and np.any(autoresets):
            envs.reset(options={"reset_mask": autoresets})

    # check that the environment is still recording then take a step to take the number of steps > video length
    assert envs.recording
    envs.step(envs.action_space.sample())
    assert not envs.recording
    envs.close()

    # check that only one video is recorded
    assert os.path.isdir("videos")
    mp4_files = [file for file in os.listdir("videos") if file.endswith(".mp4")]
    shutil.rmtree("videos")
    assert len(mp4_files) == 1


def test_record_video_step_returns_arrays_not_scalars():
    """Regression test for https://github.com/Farama-Foundation/Gymnasium/issues/1580.

    ``RecordVideo.step`` previously declared a return type of
    ``tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]``, which
    misled static type checkers (Pyright/Pylance) into thinking that
    ``terminations`` / ``truncations`` were Python ``bool``s rather than
    numpy arrays. At runtime they are arrays of shape ``(num_envs,)``, the
    same as the underlying :class:`VectorEnv.step`, so the annotation now
    matches the runtime contract.
    """
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=4,
        render_mode="rgb_array",
        vectorization_mode=gym.VectorizeMode.SYNC,
    )
    envs = RecordVideo(envs, "videos", video_aspect_ratio=(1, 1))

    envs.reset(seed=42)
    envs.action_space.seed(42)
    obs, rewards, terminations, truncations, info = envs.step(
        envs.action_space.sample()
    )

    try:
        assert isinstance(rewards, np.ndarray)
        assert rewards.shape == (4,)
        assert isinstance(terminations, np.ndarray)
        assert terminations.shape == (4,)
        assert isinstance(truncations, np.ndarray)
        assert truncations.shape == (4,)
        # The caller pattern from the original bug report — calling array
        # methods on the returned terminations/truncations — must work.
        done = terminations | truncations
        assert isinstance(done, np.ndarray)
        assert done.shape == (4,)
        _ = done.any()
    finally:
        envs.close()
        if os.path.isdir("videos"):
            shutil.rmtree("videos")


@pytest.mark.parametrize("num_envs", [1, 3])
def test_render_does_not_add_frames_to_recording(tmp_path, num_envs):
    """Calling ``render()`` while recording must not add frames to the video.

    The vector entry point of CartPole returns a list of frames from ``render()``,
    which was appended to the recorded frames on top of the tiled frame captured by
    ``reset`` and ``step``. This inflated the video, and for several sub-environments
    the frame sizes differed so that ``close`` failed to write it.
    """
    envs = gym.make_vec("CartPole-v1", num_envs=num_envs, render_mode="rgb_array")
    envs = RecordVideo(envs, str(tmp_path), episode_trigger=lambda episode_id: True)

    envs.reset(seed=123)
    envs.action_space.seed(123)
    for _ in range(5):
        envs.step(envs.action_space.sample())
        envs.render()

    assert len(envs.recorded_frames) == 6
    assert len({frame.shape for frame in envs.recorded_frames}) == 1

    envs.close()
    assert any(file.endswith(".mp4") for file in os.listdir(tmp_path))


def test_incompatible_render_mode():
    """Construction with a render mode that yields no image fails cleanly.

    The message used to be split across two arguments of `ValueError`, so
    `str(e)` printed a tuple and the sentence telling the user what to do
    arrived quoted inside it. `__del__` then ran on the half-built wrapper and
    raised an AttributeError of its own, which Python reports as an ignored
    exception on top of the real one.
    """
    envs = gym.make_vec("CartPole-v1", num_envs=2)  # render_mode is None

    with pytest.raises(ValueError) as exc_info:
        RecordVideo(envs, "videos")

    assert len(exc_info.value.args) == 1
    assert "such as rgb_array" in str(exc_info.value)

    envs.close()

    # `__del__` on a wrapper whose `__init__` never reached `recorded_frames`.
    RecordVideo.__new__(RecordVideo).__del__()


@pytest.mark.parametrize(
    ("num_envs", "video_aspect_ratio", "expected_rows", "expected_cols"),
    [
        (6, (1, 1), 3, 2),
        (2, (1, 1), 2, 1),
        (2, (16, 9), 1, 2),
        (6, (1, 4), 6, 1),
    ],
)
def test_grid_aspect_ratio_selection(
    tmp_path, num_envs, video_aspect_ratio, expected_rows, expected_cols
):
    """Test that grid layout searches all divisors and compares ratios symmetrically."""
    envs = gym.make_vec(
        "CartPole-v1",
        num_envs=num_envs,
        render_mode="rgb_array",
        vectorization_mode=gym.VectorizeMode.SYNC,
    )
    envs = RecordVideo(
        envs,
        str(tmp_path),
        video_aspect_ratio=video_aspect_ratio,
        episode_trigger=lambda ep: ep == 0,
    )
    try:
        envs.reset(seed=0)
        assert envs.frame_rows == expected_rows
        assert envs.frame_cols == expected_cols
        assert envs.recorded_frames[0].shape == (
            expected_rows * 400,
            expected_cols * 600,
            3,
        )
    finally:
def test_frames_freed_after_recording(tmp_path):
    """Tests that saving a video frees its frames without relying on the garbage collector."""
    envs = gym.make_vec("CartPole-v1", num_envs=2, render_mode="rgb_array")
    envs = RecordVideo(envs, str(tmp_path), episode_trigger=lambda _: True)

    gc.collect()
    gc.disable()
    try:
        envs.reset(seed=123)
        envs.step(envs.action_space.sample())
        frames = [weakref.ref(frame) for frame in envs.recorded_frames]
        assert len(frames) == 2

        envs.stop_recording()
        assert all(frame() is None for frame in frames)
    finally:
        gc.enable()
        envs.close()
