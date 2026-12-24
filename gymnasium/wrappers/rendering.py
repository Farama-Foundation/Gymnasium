"""A collections of rendering-based wrappers.

* ``RenderCollection`` - Collects rendered frames into a list
* ``RecordVideo`` - Records a video of the environments
* ``HumanRendering`` - Provides human rendering of environments with ``"rgb_array"``
* ``AddWhiteNoise`` - Randomly replaces pixels with white noise
* ``ObstructView`` - Randomly places patches of white noise to obstruct the pixel rendering
"""

from __future__ import annotations

import gc
import os
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Generic, SupportsFloat, cast

import numpy as np

import gymnasium as gym
from gymnasium import error, logger
from gymnasium.core import ActType, ObsType, RenderFrame
from gymnasium.error import DependencyNotInstalled, InvalidProbability
from gymnasium.utils import seeding

__all__ = [
    "RenderCollection",
    "RecordVideo",
    "HumanRendering",
    "AddWhiteNoise",
    "ObstructView",
]


class RenderCollection(
    gym.Wrapper[ObsType, ActType, ObsType, ActType],
    Generic[ObsType, ActType],
    gym.utils.RecordConstructorArgs,
):
    """Collect rendered frames of an environment such ``render`` returns a ``list[RenderedFrame]``.

    No vector version of the wrapper exists.

    Example - Return the list of frames for the number of steps ``render`` wasn't called.
        >>> import gymnasium as gym
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> env = RenderCollection(env)
        >>> _ = env.reset(seed=123)
        >>> for _ in range(5):
        ...     _ = env.step(env.action_space.sample())
        ...
        >>> frames = env.render()
        >>> len(frames)
        6

        >>> frames = env.render()
        >>> len(frames)
        0

    Example - Return the list of frames for the number of steps the episode was running.
        >>> import gymnasium as gym
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> env = RenderCollection(env, pop_frames=False)
        >>> _ = env.reset(seed=123)
        >>> for _ in range(5):
        ...     _ = env.step(env.action_space.sample())
        ...
        >>> frames = env.render()
        >>> len(frames)
        6

        >>> frames = env.render()
        >>> len(frames)
        6

    Example - Collect all frames for all episodes, without clearing them when render is called
        >>> import gymnasium as gym
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> env = RenderCollection(env, pop_frames=False, reset_clean=False)
        >>> _ = env.reset(seed=123)
        >>> for _ in range(5):
        ...     _ = env.step(env.action_space.sample())
        ...
        >>> _ = env.reset(seed=123)
        >>> for _ in range(5):
        ...     _ = env.step(env.action_space.sample())
        ...
        >>> frames = env.render()
        >>> len(frames)
        12

        >>> frames = env.render()
        >>> len(frames)
        12

    Change logs:
     * v0.26.2 - Initially added
    """

    def __init__(
        self,
        env: gym.Env[ObsType, ActType],
        pop_frames: bool = True,
        reset_clean: bool = True,
    ):
        """Initialize a :class:`RenderCollection` instance.

        Args:
            env: The environment that is being wrapped
            pop_frames (bool): If true, clear the collection frames after ``meth:render`` is called. Default value is ``True``.
            reset_clean (bool): If true, clear the collection frames when ``meth:reset`` is called. Default value is ``True``.
        """
        gym.utils.RecordConstructorArgs.__init__(
            self, pop_frames=pop_frames, reset_clean=reset_clean
        )
        gym.Wrapper.__init__(self, env)

        if env.render_mode is None:
            raise ValueError("Expected env.render_mode to be not None")
        if env.render_mode.endswith("_list"):
            raise ValueError(
                f"Expected env.render_mode to not end with '_list', got '{env.render_mode}'"
            )

        self.frame_list: list[RenderFrame] = []
        self.pop_frames = pop_frames
        self.reset_clean = reset_clean

        self.metadata = deepcopy(self.env.metadata)
        if f"{self.env.render_mode}_list" not in self.metadata["render_modes"]:
            self.metadata["render_modes"].append(f"{self.env.render_mode}_list")

    @property
    def render_mode(self):
        """Returns the collection render_mode name."""
        return f"{self.env.render_mode}_list"

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Perform a step in the base environment and collect a frame."""
        output = super().step(action)
        self.frame_list.append(super().render())
        return output

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        """Reset the base environment, eventually clear the frame_list, and collect a frame."""
        output = super().reset(seed=seed, options=options)

        if self.reset_clean:
            self.frame_list = []
        self.frame_list.append(super().render())

        return output

    def render(self) -> list[RenderFrame]:
        """Returns the collection of frames and, if pop_frames = True, clears it."""
        frames = self.frame_list
        if self.pop_frames:
            self.frame_list = []

        return frames


class RecordVideo(
    gym.Wrapper[ObsType, ActType, ObsType, ActType],
    Generic[ObsType, ActType],
    gym.utils.RecordConstructorArgs,
):
    """Records videos of environment episodes using the environment's render function.

    .. py:currentmodule:: gymnasium.utils.save_video

    Usually, you only want to record episodes intermittently, say every hundredth episode or at every thousandth environment step.
    To do this, you can specify ``episode_trigger`` or ``step_trigger``.
    They should be functions returning a boolean that indicates whether a recording should be started at the
    current episode or step, respectively.

    The ``episode_trigger`` should return ``True`` on the episode when recording should start.
    The ``step_trigger`` should return ``True`` on the n-th environment step that the recording should be started, where n sums over all previous episodes.
    If neither :attr:`episode_trigger` nor ``step_trigger`` is passed, a default ``episode_trigger`` will be employed, i.e. :func:`capped_cubic_video_schedule`.
    This function starts a video at every episode that is a power of 3 until 1000 and then every 1000 episodes.
    By default, the recording will be stopped once reset is called.
    However, you can also create recordings of fixed length (possibly spanning several episodes)
    by passing a strictly positive value for ``video_length``.

    Examples - Run the environment for 50 episodes, and save the video every 10 episodes starting from the 0th:
        >>> import os
        >>> import gymnasium as gym
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> trigger = lambda t: t % 10 == 0
        >>> env = RecordVideo(env, video_folder="./save_videos1", episode_trigger=trigger, disable_logger=True)
        >>> for i in range(50):
        ...     termination, truncation = False, False
        ...     _ = env.reset(seed=123)
        ...     while not (termination or truncation):
        ...         obs, rew, termination, truncation, info = env.step(env.action_space.sample())
        ...
        >>> env.close()
        >>> len(os.listdir("./save_videos1"))
        5

    Examples - Run the environment for 5 episodes, start a recording every 200th step, making sure each video is 100 frames long:
        >>> import os
        >>> import gymnasium as gym
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> trigger = lambda t: t % 200 == 0
        >>> env = RecordVideo(env, video_folder="./save_videos2", step_trigger=trigger, video_length=100, disable_logger=True)
        >>> for i in range(5):
        ...     termination, truncation = False, False
        ...     _ = env.reset(seed=123)
        ...     _ = env.action_space.seed(123)
        ...     while not (termination or truncation):
        ...         obs, rew, termination, truncation, info = env.step(env.action_space.sample())
        ...
        >>> env.close()
        >>> len(os.listdir("./save_videos2"))
        2

    Examples - Run 3 episodes, record everything, but in chunks of 1000 frames:
        >>> import os
        >>> import gymnasium as gym
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> env = RecordVideo(env, video_folder="./save_videos3", video_length=1000, disable_logger=True)
        >>> for i in range(3):
        ...     termination, truncation = False, False
        ...     _ = env.reset(seed=123)
        ...     while not (termination or truncation):
        ...         obs, rew, termination, truncation, info = env.step(env.action_space.sample())
        ...
        >>> env.close()
        >>> len(os.listdir("./save_videos3"))
        2

    Change logs:
     * v0.25.0 - Initially added to replace ``wrappers.monitoring.VideoRecorder``
    """

    def __init__(
        self,
        env: gym.Env[ObsType, ActType],
        video_folder: str,
        episode_trigger: Callable[[int], bool] | None = None,
        step_trigger: Callable[[int], bool] | None = None,
        video_length: int = 0,
        name_prefix: str = "rl-video",
        fps: int | None = None,
        disable_logger: bool = True,
        gc_trigger: Callable[[int], bool] | None = lambda episode: True,
    ):
        """Wrapper records videos of rollouts.

        Args:
            env: The environment that will be wrapped
            video_folder (str): The folder where the recordings will be stored
            episode_trigger: Function that accepts an integer and returns ``True`` iff a recording should be started at this episode
            step_trigger: Function that accepts an integer and returns ``True`` iff a recording should be started at this step
            video_length (int): The length of recorded episodes. If 0, entire episodes are recorded.
                Otherwise, snippets of the specified length are captured
            name_prefix (str): Will be prepended to the filename of the recordings
            fps (int): The frame per second in the video. Provides a custom video fps for environment, if ``None`` then
                the environment metadata ``render_fps`` key is used if it exists, otherwise a default value of 30 is used.
            disable_logger (bool): Whether to disable moviepy logger or not, default it is disabled
            gc_trigger: Function that accepts an integer and returns ``True`` iff garbage collection should be performed after this episode
        """
        gym.utils.RecordConstructorArgs.__init__(
            self,
            video_folder=video_folder,
            episode_trigger=episode_trigger,
            step_trigger=step_trigger,
            video_length=video_length,
            name_prefix=name_prefix,
            fps=fps,
            disable_logger=disable_logger,
            gc_trigger=gc_trigger,
        )
        gym.Wrapper.__init__(self, env)

        if env.render_mode in {None, "human", "ansi"}:
            raise ValueError(
                f"Render mode is {env.render_mode}, which is incompatible with RecordVideo. "
                "Initialize your environment with a render_mode that returns an image, such as rgb_array."
            )

        if episode_trigger is None and step_trigger is None:
            from gymnasium.utils.save_video import capped_cubic_video_schedule

            episode_trigger = capped_cubic_video_schedule

        self.episode_trigger = episode_trigger
        self.step_trigger = step_trigger
        self.disable_logger = disable_logger
        self.gc_trigger = gc_trigger

        self.video_folder = os.path.abspath(video_folder)
        if os.path.isdir(self.video_folder):
            logger.warn(
                f"Overwriting existing videos at {self.video_folder} folder "
                f"(try specifying a different `video_folder` for the `RecordVideo` wrapper if this is not desired)"
            )
        os.makedirs(self.video_folder, exist_ok=True)

        if fps is None:
            fps = self.metadata.get("render_fps", 30)
        self.frames_per_sec: int = fps
        self.name_prefix: str = name_prefix
        self._video_name: str | None = None
        self.video_length: int = video_length if video_length != 0 else float("inf")
        self.recording: bool = False
        self.recorded_frames: list[RenderFrame] = []
        self.render_history: list[RenderFrame] = []

        self.step_id = -1
        self.episode_id = -1

        try:
            import moviepy  # noqa: F401
        except ImportError as e:
            raise error.DependencyNotInstalled(
                'MoviePy is not installed, run `pip install "gymnasium[other]"`'
            ) from e

    def _capture_frame(self):
        assert self.recording, "Cannot capture a frame, recording wasn't started."

        frame = self.env.render()
        if isinstance(frame, list):
            if len(frame) == 0:
                logger.warn(
                    "Trying to capture render frame but 'env.render()' has just been called. The frame cannot be captured."
                )
                return
            self.render_history += frame
            frame = frame[-1]

        if isinstance(frame, np.ndarray):
            self.recorded_frames.append(frame)
        else:
            self.stop_recording()
            logger.warn(
                f"Recording stopped: expected type of frame returned by render to be a numpy array, got instead {type(frame)}."
            )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        """Reset the environment and eventually starts a new recording."""
        obs, info = super().reset(seed=seed, options=options)
        self.episode_id += 1

        if self.recording and self.video_length == float("inf"):
            self.stop_recording()

        if self.episode_trigger and self.episode_trigger(self.episode_id):
            self.start_recording(f"{self.name_prefix}-episode-{self.episode_id}")
        if self.recording:
            self._capture_frame()
            if len(self.recorded_frames) > self.video_length:
                self.stop_recording()

        return obs, info

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Steps through the environment using action, recording observations if :attr:`self.recording`."""
        obs, rew, terminated, truncated, info = self.env.step(action)
        self.step_id += 1

        if self.step_trigger and self.step_trigger(self.step_id):
            self.start_recording(f"{self.name_prefix}-step-{self.step_id}")
        if self.recording:
            self._capture_frame()

            if len(self.recorded_frames) > self.video_length:
                self.stop_recording()

        return obs, rew, terminated, truncated, info

    def render(self) -> RenderFrame | list[RenderFrame]:
        """Compute the render frames as specified by render_mode attribute during initialization of the environment."""
        render_out = super().render()
        if self.recording and isinstance(render_out, list):
            self.recorded_frames += render_out

        if len(self.render_history) > 0:
            tmp_history = self.render_history
            self.render_history = []
            return tmp_history + render_out
        else:
            return render_out

    def close(self):
        """Closes the wrapper then the video recorder."""
        super().close()
        if self.recording:
            self.stop_recording()

    def start_recording(self, video_name: str):
        """Start a new recording. If it is already recording, stops the current recording before starting the new one."""
        if self.recording:
            self.stop_recording()

        self.recording = True
        self._video_name = video_name

    def stop_recording(self):
        """Stop current recording and saves the video."""
        assert self.recording, "stop_recording was called, but no recording was started"

        if len(self.recorded_frames) == 0:
            logger.warn("Ignored saving a video as there were zero frames to save.")
        else:
            try:
                from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
            except ImportError as e:
                raise error.DependencyNotInstalled(
                    'MoviePy is not installed, run `pip install "gymnasium[other]"`'
                ) from e

            clip = ImageSequenceClip(self.recorded_frames, fps=self.frames_per_sec)
            moviepy_logger = None if self.disable_logger else "bar"
            path = os.path.join(self.video_folder, f"{self._video_name}.mp4")
            clip.write_videofile(path, logger=moviepy_logger)
            del clip

        del self.recorded_frames
        self.recorded_frames = []
        self.recording = False
        self._video_name = None

        if self.gc_trigger and self.gc_trigger(self.episode_id):
            gc.collect()

    def __del__(self):
        """Warn the user in case last video wasn't saved."""
        # `__init__` can raise before `recorded_frames` is assigned, and `__del__`
        # still runs on the half-built wrapper. Reading the attribute directly
        # raised an AttributeError that Python reports as "Exception ignored in",
        # on top of the error that actually stopped construction.
        if getattr(self, "recorded_frames", None):
            logger.warn("Unable to save last video! Did you call close()?")


class HumanRendering(
    gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs
):
    """Allows human like rendering for environments that support "rgb_array" rendering.

    This wrapper is particularly useful when you have implemented an environment that can produce
    RGB images but haven't implemented any code to render the images to the screen.
    If you want to use this wrapper with your environments, remember to specify ``"render_fps"``
    in the metadata of your environment.

    The ``render_mode`` of the wrapped environment must be either ``'rgb_array'`` or ``'rgb_array_list'``.

    Set ``return_rgb_array=True`` to display frames and return RGB images through
    this wrapper's :meth:`render`. This option requires a base environment with
    ``render_mode="rgb_array"`` and keeps that mode on the outer wrapper. Each
    successful reset/step fetches one uint8 HWC RGB frame, displays it, and caches
    an independent copy. Calls to render return fresh copies of that cache,
    without calling the base renderer or processing display events again.

    With this option, reset is required before rendering, and again after a
    failed reset/step/render update. A terminal frame remains available until
    reset or close. Closing is idempotent and permanently closes this wrapper.
    Frame dimensions must remain constant. Depth images and lists are not
    supported by this option.

    Use ``RecordVideo(HumanRendering(env, return_rgb_array=True), ...)`` to record
    the same cached frames that are displayed. RenderCollection and
    AddRenderObservation can likewise wrap this instance. Placing RecordVideo
    inside HumanRendering can cause extra base render calls. In that order, the
    recorder then receives the base environment's frames directly, so the base
    renderer must keep those returned frames stable for recording. The default
    ``return_rgb_array=False`` behavior and automatic human-rendering fallback
    in :func:`gymnasium.make` are unchanged.

    A vector version exists, but ``return_rgb_array`` is only supported by this
    scalar wrapper. Pygame uses a process-wide display; this option does not add
    support for multiple concurrent windows or background event processing.

    Example:
        >>> import gymnasium as gym
        >>> from gymnasium.wrappers import HumanRendering
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> wrapped = HumanRendering(env)
        >>> obs, _ = wrapped.reset()     # This will start rendering to the screen

        The wrapper can also be applied directly when the environment is instantiated, simply by passing
        ``render_mode="human"`` to ``make``. The wrapper will only be applied if the environment does not
        implement human-rendering natively (i.e. ``render_mode`` does not contain ``"human"``).

        >>> env = gym.make("phys2d/CartPole-v1", render_mode="human")      # CartPoleJax-v1 doesn't implement human-rendering natively
        >>> obs, _ = env.reset()     # This will start rendering to the screen

        Warning: If the base environment uses ``render_mode="rgb_array_list"``, its (i.e. the *base environment's*) render method
        will always return an empty list:

        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array_list")
        >>> wrapped = HumanRendering(env)
        >>> obs, _ = wrapped.reset()
        >>> env.render() # env.render() will always return an empty list!
        []

    Change logs:
     * v0.25.0 - Initially added
    """

    ACCEPTED_RENDER_MODES = [
        "rgb_array",
        "rgb_array_list",
        "depth_array",
        "depth_array_list",
    ]

    def __init__(
        self, env: gym.Env[ObsType, ActType], *, return_rgb_array: bool = False
    ):
        """Initialize a :class:`HumanRendering` instance.

        Args:
            env: The environment that is being wrapped
            return_rgb_array: Cache the displayed RGB frame and return a copy from render.
        """
        gym.utils.RecordConstructorArgs.__init__(
            self, return_rgb_array=return_rgb_array
        )
        gym.Wrapper.__init__(self, env)

        self.screen_size = None
        self.window = None  # Has to be initialized before asserts, as self.window is used in auto close
        self.clock = None
        self.return_rgb_array = return_rgb_array
        self._cached_rgb_array: np.ndarray | None = None
        self._needs_reset = True
        self._closed = False

        if not isinstance(return_rgb_array, bool):
            raise TypeError("return_rgb_array must be a boolean.")
        if return_rgb_array and self.env.render_mode != "rgb_array":
            raise ValueError(
                "return_rgb_array=True requires env.render_mode='rgb_array'."
            )

        if self.env.render_mode not in self.ACCEPTED_RENDER_MODES:
            raise ValueError(
                f"Expected env.render_mode to be one of {self.ACCEPTED_RENDER_MODES} but got '{self.env.render_mode}'"
            )
        if "render_fps" not in self.env.metadata:
            raise ValueError(
                "The base environment must specify 'render_fps' to be used with the HumanRendering wrapper"
            )

        if return_rgb_array:
            self.metadata = deepcopy(self.env.metadata)
            self.metadata["render_modes"] = ["rgb_array"]
        elif "human" not in self.metadata["render_modes"]:
            self.metadata = deepcopy(self.env.metadata)
            self.metadata["render_modes"].append("human")

    @property
    def render_mode(self):
        """Return ``'rgb_array'`` when frame access is enabled, otherwise ``'human'``."""
        return "rgb_array" if self.return_rgb_array else "human"

    def _check_open(self):
        """Reject reuse after closing an RGB-returning wrapper."""
        if self._closed:
            raise error.ClosedEnvironmentError(
                "This HumanRendering wrapper has been closed."
            )

    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict]:
        """Perform a step in the base environment and render a frame to the screen."""
        if self.return_rgb_array:
            self._check_open()
            if self._needs_reset:
                raise error.ResetNeeded("Call reset before stepping HumanRendering.")
            self._cached_rgb_array = None
            self._needs_reset = True
        result = super().step(action)
        self._render_frame()
        if self.return_rgb_array:
            self._needs_reset = False
        return result

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        """Reset the base environment and render a frame to the screen."""
        if self.return_rgb_array:
            self._check_open()
            self._cached_rgb_array = None
            self._needs_reset = True
        result = super().reset(seed=seed, options=options)
        self._render_frame()
        if self.return_rgb_array:
            self._needs_reset = False
        return result

    def render(self) -> np.ndarray | None:
        """Return a copy of the last displayed RGB frame when enabled, otherwise None."""
        if self.return_rgb_array:
            self._check_open()
            if self._needs_reset or self._cached_rgb_array is None:
                raise error.ResetNeeded("Call reset to obtain a displayed RGB frame.")
            return self._cached_rgb_array.copy()
        return None

    def _render_frame(self):
        """Fetch the last frame from the base environment and render it to the screen."""
        try:
            import pygame
        except ImportError as e:
            raise DependencyNotInstalled(
                'pygame is not installed, run `pip install "gymnasium[classic-control]"`'
            ) from e
        assert self.env.render_mode is not None
        if self.env.render_mode.endswith("_list"):
            last_rgb_array = self.env.render()
            assert isinstance(last_rgb_array, list)
            last_rgb_array = last_rgb_array[-1]
        else:
            last_rgb_array = self.env.render()

        if self.return_rgb_array:
            if not (
                isinstance(last_rgb_array, np.ndarray)
                and last_rgb_array.dtype == np.uint8
                and last_rgb_array.ndim == 3
                and last_rgb_array.shape[2] == 3
                and min(last_rgb_array.shape[:2]) > 0
            ):
                raise ValueError(
                    "Expected a nonempty uint8 RGB frame with shape (height, width, 3)."
                )
            # Own the exact pixels displayed even when the environment reuses its buffer.
            last_rgb_array = last_rgb_array.copy()

        assert isinstance(last_rgb_array, np.ndarray), (
            f"Expected `env.render()` to return a numpy array, actually returned {type(last_rgb_array)}"
        )

        rgb_array = np.transpose(last_rgb_array, axes=(1, 0, 2))

        if self.screen_size is None:
            self.screen_size = rgb_array.shape[:2]

        if self.return_rgb_array and self.screen_size != rgb_array.shape[:2]:
            raise ValueError("The displayed RGB frame dimensions must remain constant.")

        assert self.screen_size == rgb_array.shape[:2], (
            f"The shape of the rgb array has changed from {self.screen_size} to {rgb_array.shape[:2]}"
        )

        if self.window is None:
            pygame.display.init()
            self.window = pygame.display.set_mode(self.screen_size)

        if self.clock is None:
            self.clock = pygame.time.Clock()

        surf = pygame.surfarray.make_surface(rgb_array)
        self.window.blit(surf, (0, 0))
        pygame.event.pump()
        self.clock.tick(self.metadata["render_fps"])
        pygame.display.flip()
        if self.return_rgb_array:
            self._cached_rgb_array = last_rgb_array

    def close(self):
        """Close the rendering window."""
        if self.return_rgb_array:
            if self._closed:
                return
            self._closed = True
            self._cached_rgb_array = None
            self._needs_reset = True
        try:
            if self.window is not None:
                import pygame

                pygame.display.quit()
                pygame.quit()
        finally:
            if self.return_rgb_array:
                self.window = self.clock = self.screen_size = None
            super().close()


class AddWhiteNoise(
    gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs
):
    """Randomly replaces pixels with white noise.

    If used with ``render_mode="rgb_array"`` and ``AddRenderObservation``, it will
    make observations noisy.
    The environment may also become partially-observable, turning the MDP into a POMDP.
    The noise comes from the wrapper's own generator, which is reseeded when ``reset``
    is given a seed, so rendering does not change the environment's random draws.

    Example - Every pixel will be replaced by white noise with probability 0.5:
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> env = AddWhiteNoise(env, probability_of_noise_per_pixel=0.5)
        >>> env = HumanRendering(env)
        >>> obs, _ = env.reset(seed=123)
        >>> obs, *_ = env.step(env.action_space.sample())
    """

    def __init__(
        self,
        env: gym.Env[ObsType, ActType],
        probability_of_noise_per_pixel: float,
        is_noise_grayscale: bool = False,
    ):
        """Wrapper replaces random pixels with white noise.

        Args:
            env: The environment that is being wrapped
            probability_of_noise_per_pixel: the probability that a pixel is white noise
            is_noise_grayscale: if True, RGB noise is converted to grayscale
        """
        if not 0 <= probability_of_noise_per_pixel < 1:
            raise InvalidProbability(
                f"probability_of_noise_per_pixel should be in the interval [0,1). Received {probability_of_noise_per_pixel}"
            )

        gym.utils.RecordConstructorArgs.__init__(
            self,
            probability_of_noise_per_pixel=probability_of_noise_per_pixel,
            is_noise_grayscale=is_noise_grayscale,
        )
        gym.Wrapper.__init__(self, env)

        self.probability_of_noise_per_pixel = probability_of_noise_per_pixel
        self.is_noise_grayscale = is_noise_grayscale
        self._noise_rng, _ = seeding.np_random()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        """Reset the base environment and, if a seed is given, reseed the noise generator."""
        if seed is not None:
            self._noise_rng, _ = seeding.np_random(seed)
        return super().reset(seed=seed, options=options)

    def render(self) -> np.ndarray:
        """Compute the render frames as specified by render_mode attribute during initialization of the environment, then add white noise."""
        render_out = cast(np.ndarray, super().render())

        if self.is_noise_grayscale:
            noise = (
                self._noise_rng.integers(
                    (0, 0, 0),
                    255 * np.array([0.2989, 0.5870, 0.1140]),
                    size=render_out.shape,
                    dtype=np.uint8,
                )
                .sum(-1, keepdims=True, dtype=np.uint8)
                .repeat(3, -1)
            )
        else:
            noise = self._noise_rng.integers(
                0,
                255,
                size=render_out.shape,
                dtype=np.uint8,
            )

        mask = (
            self._noise_rng.random(render_out.shape[0:2])
            < self.probability_of_noise_per_pixel
        )

        return np.where(mask[..., None], noise, render_out)


class ObstructView(
    gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs
):
    """Randomly obstructs rendering with white noise patches.

    If used with ``render_mode="rgb_array"`` and ``AddRenderObservation``, it will
    make observations noisy.
    The number of patches depends on how many pixels we want to obstruct.
    Depending on the size of the patches, the environment may become
    partially-observable, turning the MDP into a POMDP.
    The noise comes from the wrapper's own generator, which is reseeded when ``reset``
    is given a seed, so rendering does not change the environment's random draws.

    Example - Obstruct 50% of the pixels with patches of size 50x50 pixels:
        >>> env = gym.make("LunarLander-v3", render_mode="rgb_array")
        >>> env = ObstructView(env, obstructed_pixels_ratio=0.5, obstruction_width=50)
        >>> env = HumanRendering(env)
        >>> obs, _ = env.reset(seed=123)
        >>> obs, *_ = env.step(env.action_space.sample())
    """

    def __init__(
        self,
        env: gym.Env[ObsType, ActType],
        obstructed_pixels_ratio: float,
        obstruction_width: int,
        is_noise_grayscale: bool = False,
    ):
        """Wrapper obstructs pixels with white noise patches.

        Args:
            env: The environment that is being wrapped
            obstructed_pixels_ratio: the percentage of pixels obstructed with white noise
            obstruction_width: the width of the obstruction patches
            is_noise_grayscale: if True, RGB noise is converted to grayscale
        """
        if not 0 <= obstructed_pixels_ratio < 1:
            raise ValueError(
                f"obstructed_pixels_ratio should be in the interval [0,1). Received {obstructed_pixels_ratio}"
            )

        if obstruction_width < 1:
            raise ValueError(
                f"obstruction_width should be larger or equal than 1. Received {obstruction_width}"
            )

        gym.utils.RecordConstructorArgs.__init__(
            self,
            obstructed_pixels_ratio=obstructed_pixels_ratio,
            obstruction_width=obstruction_width,
            is_noise_grayscale=is_noise_grayscale,
        )
        gym.Wrapper.__init__(self, env)

        self.obstruction_centers_ratio = obstructed_pixels_ratio / obstruction_width**2
        self.obstruction_width = obstruction_width
        self.is_noise_grayscale = is_noise_grayscale
        self._noise_rng, _ = seeding.np_random()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        """Reset the base environment and, if a seed is given, reseed the noise generator."""
        if seed is not None:
            self._noise_rng, _ = seeding.np_random(seed)
        return super().reset(seed=seed, options=options)

    def render(self) -> RenderFrame:
        """Compute the render frames as specified by render_mode attribute during initialization of the environment, then add white noise patches."""
        render_out = cast(np.ndarray, super().render())

        render_shape = render_out.shape
        n_pixels = render_shape[0] * render_shape[1]
        n_obstructions = int(n_pixels * self.obstruction_centers_ratio)
        centers = self._noise_rng.integers(0, n_pixels, n_obstructions)
        centers = np.unravel_index(centers, (render_shape[0], render_shape[1]))
        mask = np.zeros((render_shape[0], render_shape[1]), dtype=bool)
        low = self.obstruction_width // 2
        high = self.obstruction_width - low
        for x, y in zip(*centers, strict=True):
            mask[
                max(x - low, 0) : min(x + high, render_shape[0]),
                max(y - low, 0) : min(y + high, render_shape[1]),
            ] = True

        if self.is_noise_grayscale:
            noise = (
                self._noise_rng.integers(
                    (0, 0, 0),
                    255 * np.array([0.2989, 0.5870, 0.1140]),
                    size=render_out.shape,
                    dtype=np.uint8,
                )
                .sum(-1, keepdims=True, dtype=np.uint8)
                .repeat(3, -1)
            )
        else:
            noise = self._noise_rng.integers(
                0,
                255,
                size=render_out.shape,
                dtype=np.uint8,
            )

        return np.where(mask[..., None], noise, render_out)
