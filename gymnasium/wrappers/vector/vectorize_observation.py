"""Vectorizes observation wrappers to works for `VectorEnv`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any, cast

import numpy as np

from gymnasium import Space, spaces
from gymnasium.core import ActType, Env, ObsType, WrapperObsType
from gymnasium.logger import warn
from gymnasium.vector import VectorEnv, VectorObservationWrapper, VectorWrapper
from gymnasium.vector.utils import batch_space, concatenate, create_empty_array, iterate
from gymnasium.vector.vector_env import ArrayType, AutoresetMode
from gymnasium.wrappers import transform_observation


class TransformObservation(
    VectorObservationWrapper[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Transforms an observation via a function provided to the wrapper.

    This function allows the manual specification of the vector-observation function as well as the single-observation function.
    This is desirable when, for example, it is possible to process vector observations in parallel or via other more optimized methods.
    Otherwise, the ``VectorizeTransformObservation`` should be used instead, where only ``single_func`` needs to be defined.

    Example - Without observation transformation:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs
        array([[ 0.01823519, -0.0446179 , -0.02796401, -0.03156282],
               [ 0.02852531,  0.02858594,  0.0469136 ,  0.02480598],
               [ 0.03517495, -0.000635  , -0.01098382, -0.03203924]],
              dtype=float32)
          >>> envs.close()

    Example - With observation transformation:
        >>> import gymnasium as gym
        >>> from gymnasium.spaces import Box
        >>> from gymnasium.wrappers.vector import TransformObservation
        >>> def scale_and_shift(obs):
        ...     return (obs - 1.0) * 2.0
        ...
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> space = envs.single_observation_space
        >>> new_space = Box(low=scale_and_shift(space.low), high=scale_and_shift(space.high))
        >>> envs = TransformObservation(envs, func=scale_and_shift, single_observation_space=new_space)
        >>> obs, info = envs.reset(seed=123)
        >>> obs
        array([[-1.9635296, -2.0892358, -2.055928 , -2.0631256],
               [-1.9429494, -1.9428282, -1.9061728, -1.9503881],
               [-1.9296501, -2.00127  , -2.0219676, -2.0640786]], dtype=float32)
        >>> assert envs.observation_space.contains(obs)
        >>> assert all(envs.single_observation_space.contains(o) for o in obs)
        >>> envs.close()
    """

    single_observation_space: Space
    observation_space: Space
    func: Callable[[ObsType], WrapperObsType]

    def __init__(
        self,
        env: VectorEnv[ObsType, ActType, ArrayType],
        func: Callable[[ObsType], WrapperObsType],
        observation_space: Space | None = None,
        single_observation_space: Space | None = None,
    ) -> None:
        """Constructor for the transform observation wrapper.

        Args:
            env: The vector environment to wrap
            func: A function that will transform the vector observation. If this transformed observation is outside the observation space of ``env.observation_space`` then provide an ``observation_space``.
            observation_space: The observation spaces of the wrapper. If None, then it is computed from ``single_observation_space``. If ``single_observation_space`` is not provided either, then it is assumed to be the same as ``env.observation_space``.
            single_observation_space: The observation space of the non-vectorized environment. If None, then it is assumed the same as ``env.single_observation_space``.
        """
        super().__init__(env)

        if observation_space is None:
            if single_observation_space is not None:
                self.single_observation_space = single_observation_space
                self.observation_space = batch_space(
                    single_observation_space, self.num_envs
                )
        else:
            self.observation_space = observation_space
            if single_observation_space is not None:
                self.single_observation_space = single_observation_space
            # TODO: We could compute single_observation_space from the observation_space if only the latter is provided and avoid the warning below.
        if self.observation_space != batch_space(
            self.single_observation_space, self.num_envs
        ):
            warn(
                f"For {env}, the observation space and the batched single observation space don't match as expected, observation_space={env.observation_space}, batched single_observation_space={batch_space(self.single_observation_space, self.num_envs)}"
            )

        self.func = func

    def observations(self, observations: ObsType) -> WrapperObsType:
        """Apply function to the vector observation."""
        return self.func(observations)


class VectorizeTransformObservation(
    VectorObservationWrapper[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Vectorizes a single-agent transform observation wrapper for vector environments.

    Most of the lambda observation wrappers for single agent environments have vectorized implementations,
    it is advised that users simply use those instead via importing from `gymnasium.wrappers.vector...`.
    The following example illustrate use-cases where a custom lambda observation wrapper is required.

    Example - The normal observation:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> envs.close()
        >>> obs
        array([[ 0.01823519, -0.0446179 , -0.02796401, -0.03156282],
               [ 0.02852531,  0.02858594,  0.0469136 ,  0.02480598],
               [ 0.03517495, -0.000635  , -0.01098382, -0.03203924]],
              dtype=float32)

    Example - Applying a custom lambda observation wrapper that duplicates the observation from the environment
        >>> import numpy as np
        >>> import gymnasium as gym
        >>> from gymnasium.spaces import Box
        >>> from gymnasium.wrappers import TransformObservation
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> old_space = envs.single_observation_space
        >>> new_space = Box(low=np.array([old_space.low, old_space.low]), high=np.array([old_space.high, old_space.high]))
        >>> envs = VectorizeTransformObservation(envs, wrapper=TransformObservation, func=lambda x: np.array([x, x]), observation_space=new_space)
        >>> obs, info = envs.reset(seed=123)
        >>> envs.close()
        >>> obs
        array([[[ 0.01823519, -0.0446179 , -0.02796401, -0.03156282],
                [ 0.01823519, -0.0446179 , -0.02796401, -0.03156282]],
        <BLANKLINE>
               [[ 0.02852531,  0.02858594,  0.0469136 ,  0.02480598],
                [ 0.02852531,  0.02858594,  0.0469136 ,  0.02480598]],
        <BLANKLINE>
               [[ 0.03517495, -0.000635  , -0.01098382, -0.03203924],
                [ 0.03517495, -0.000635  , -0.01098382, -0.03203924]]],
              dtype=float32)
    """

    class _SingleEnv(Env):
        """Fake single-agent environment used for the single-agent wrapper."""

        observation_space: Space

        def __init__(self, observation_space: Space) -> None:
            """Constructor for the fake environment."""
            self.observation_space = observation_space

    autoreset_mode: AutoresetMode
    wrapper: transform_observation.TransformObservation
    single_observation_space: Space
    observation_space: Space
    same_out: bool
    out: np.ndarray

    def __init__(
        self,
        env: VectorEnv[ObsType, ActType, ArrayType],
        wrapper: type[transform_observation.TransformObservation],
        **kwargs: Any,
    ) -> None:
        """Constructor for the vectorized transform observation wrapper.

        Args:
            env: The vector environment to wrap.
            wrapper: The wrapper to vectorize
            **kwargs: Keyword argument for the wrapper
        """
        # Skips `VectorObservationWrapper.__init__` as it rejects same-step autoreset, supported by `step` transforming `info["final_obs"]`
        VectorWrapper.__init__(self, env)

        if "autoreset_mode" not in env.metadata:
            warn(
                f"Vector environment ({env}) is missing `autoreset_mode` metadata key."
            )
            self.autoreset_mode = AutoresetMode.NEXT_STEP
        else:
            if not isinstance(env.metadata["autoreset_mode"], AutoresetMode):
                raise TypeError(
                    f"Expected env.metadata['autoreset_mode'] to be an AutoresetMode, got {type(env.metadata['autoreset_mode'])}"
                )
            self.autoreset_mode = env.metadata["autoreset_mode"]

        self.wrapper = wrapper(
            self._SingleEnv(self.env.single_observation_space), **kwargs
        )
        self.single_observation_space = self.wrapper.observation_space
        self.observation_space = batch_space(
            self.single_observation_space, self.num_envs
        )

        self.same_out = self.observation_space == self.env.observation_space
        # ty doesn't support `@single_dispatch` yet
        self.out = create_empty_array(self.single_observation_space, self.num_envs)  # ty:ignore[invalid-assignment]

    def step(
        self, actions: ActType
    ) -> tuple[WrapperObsType, ArrayType, ArrayType, ArrayType, dict[str, Any]]:
        """Steps through the vector environments, transforming the observation and for final obs individually transformed."""
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        obs = self.observations(obs)

        if self.autoreset_mode == AutoresetMode.SAME_STEP and "final_obs" in infos:
            final_obs = infos["final_obs"]

            for i, (sub_obs, has_final_obs) in enumerate(
                zip(final_obs, infos["_final_obs"], strict=True)
            ):
                if has_final_obs:
                    final_obs[i] = self.wrapper.observation(sub_obs)

        return obs, rewards, terminations, truncations, infos

    def observations(self, observations: ObsType) -> WrapperObsType:
        """Iterates over the vector observations applying the single-agent wrapper ``observation`` then concatenates the observations together again."""
        if self.same_out:
            observations_out = concatenate(
                self.single_observation_space,
                tuple(
                    self.wrapper.func(obs)
                    for obs in iterate(self.observation_space, observations)
                ),
                observations,
            )
        else:
            observations_out = deepcopy(
                concatenate(
                    self.single_observation_space,
                    tuple(
                        self.wrapper.func(obs)
                        for obs in iterate(self.env.observation_space, observations)
                    ),
                    self.out,
                )
            )
        # ty doesn't support `@single_dispatch` yet
        return observations_out  # ty:ignore[invalid-return-type]


class FilterObservation(
    VectorizeTransformObservation[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Vector wrapper for filtering dict or tuple observation spaces.

    Example - Create a vectorized environment with a Dict space to demonstrate how to filter keys:
        >>> import numpy as np
        >>> import gymnasium as gym
        >>> from gymnasium.spaces import Dict, Box
        >>> from gymnasium.wrappers import TransformObservation
        >>> from gymnasium.wrappers.vector import VectorizeTransformObservation, FilterObservation
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> make_dict = lambda x: {"obs": x, "junk": np.array([0.0])}
        >>> new_space = Dict({"obs": envs.single_observation_space, "junk": Box(low=-1.0, high=1.0)})
        >>> envs = VectorizeTransformObservation(env=envs, wrapper=TransformObservation, func=make_dict, observation_space=new_space)
        >>> envs = FilterObservation(envs, ["obs"])
        >>> obs, info = envs.reset(seed=123)
        >>> envs.close()
        >>> obs
        {'obs': array([[ 0.01823519, -0.0446179 , -0.02796401, -0.03156282],
               [ 0.02852531,  0.02858594,  0.0469136 ,  0.02480598],
               [ 0.03517495, -0.000635  , -0.01098382, -0.03203924]],
              dtype=float32)}
    """

    def __init__(
        self,
        env: VectorEnv[ObsType, ActType, ArrayType],
        filter_keys: Sequence[str | int],
    ) -> None:
        """Constructor for the filter observation wrapper.

        Args:
            env: The vector environment to wrap
            filter_keys: The subspaces to be included, use a list of strings or integers for ``Dict`` and ``Tuple`` spaces respectively
        """
        super().__init__(
            env, transform_observation.FilterObservation, filter_keys=filter_keys
        )


class FlattenObservation(
    VectorizeTransformObservation[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Observation wrapper that flattens the observation.

    Example:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CarRacing-v3", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 96, 96, 3)
        >>> envs = FlattenObservation(envs)
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 27648)
        >>> envs.close()
    """

    def __init__(self, env: VectorEnv[ObsType, ActType, ArrayType]) -> None:
        """Constructor for any environment's observation space that implements ``spaces.utils.flatten_space`` and ``spaces.utils.flatten``.

        Args:
            env:  The vector environment to wrap
        """
        super().__init__(env, transform_observation.FlattenObservation)


class GrayscaleObservation(
    VectorizeTransformObservation[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Observation wrapper that converts an RGB image to grayscale.

    Example:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CarRacing-v3", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 96, 96, 3)
        >>> envs = GrayscaleObservation(envs)
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 96, 96)
        >>> envs.close()
    """

    def __init__(
        self, env: VectorEnv[ObsType, ActType, ArrayType], keep_dim: bool = False
    ) -> None:
        """Constructor for an RGB image based environments to make the image grayscale.

        Args:
            env: The vector environment to wrap
            keep_dim: If to keep the channel in the observation, if ``True``, ``obs.shape == 3`` else ``obs.shape == 2``
        """
        super().__init__(
            env, transform_observation.GrayscaleObservation, keep_dim=keep_dim
        )


class ResizeObservation(
    VectorizeTransformObservation[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Resizes image observations using OpenCV to shape.

    Example:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CarRacing-v3", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 96, 96, 3)
        >>> envs = ResizeObservation(envs, shape=(28, 28))
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 28, 28, 3)
        >>> envs.close()
    """

    def __init__(
        self, env: VectorEnv[ObsType, ActType, ArrayType], shape: tuple[int, ...]
    ) -> None:
        """Constructor that requires an image environment observation space with a shape.

        Args:
            env: The vector environment to wrap
            shape: The resized observation shape
        """
        super().__init__(env, transform_observation.ResizeObservation, shape=shape)


class ReshapeObservation(
    VectorizeTransformObservation[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Reshapes array based observations to shapes.

    Example:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CarRacing-v3", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 96, 96, 3)
        >>> envs = ReshapeObservation(envs, shape=(9216, 3))
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 9216, 3)
        >>> envs.close()
    """

    def __init__(
        self, env: VectorEnv[ObsType, ActType, ArrayType], shape: tuple[int, ...]
    ) -> None:
        """Constructor for env with Box observation space that has a shape product equal to the new shape product.

        Args:
            env: The vector environment to wrap
            shape: The reshaped observation space
        """
        super().__init__(env, transform_observation.ReshapeObservation, shape=shape)


class RescaleObservation(
    VectorizeTransformObservation[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Linearly rescales observation to between a minimum and maximum value.

    Example:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("MountainCar-v0", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs.min()
        np.float32(-0.46352962)
        >>> obs.max()
        np.float32(0.0)
        >>> envs = RescaleObservation(envs, min_obs=-5.0, max_obs=5.0)
        >>> obs, info = envs.reset(seed=123)
        >>> obs.min()
        np.float32(-0.90849805)
        >>> obs.max()
        np.float32(0.0)
        >>> envs.close()
    """

    def __init__(
        self,
        env: VectorEnv[ObsType, ActType, ArrayType],
        min_obs: float | np.floating | np.integer | np.ndarray,
        max_obs: float | np.floating | np.integer | np.ndarray,
    ) -> None:
        """Constructor that requires the env observation spaces to be a :class:`Box`.

        Args:
            env: The vector environment to wrap
            min_obs: The new minimum observation bound
            max_obs: The new maximum observation bound
        """
        super().__init__(
            env,
            transform_observation.RescaleObservation,
            min_obs=min_obs,
            max_obs=max_obs,
        )


class DtypeObservation(
    VectorizeTransformObservation[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Observation wrapper for transforming the dtype of an observation.

    Example:
        >>> import numpy as np
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs.dtype
        dtype('float32')
        >>> envs = DtypeObservation(envs, dtype=np.float64)
        >>> obs, info = envs.reset(seed=123)
        >>> obs.dtype
        dtype('float64')
        >>> envs.close()
    """

    def __init__(self, env: VectorEnv[ObsType, ActType, ArrayType], dtype: Any) -> None:
        """Constructor for Dtype observation wrapper.

        Args:
            env: The vector environment to wrap
            dtype: The new dtype of the observation
        """
        super().__init__(env, transform_observation.DtypeObservation, dtype=dtype)


class AddRenderObservation(
    VectorObservationWrapper[WrapperObsType, ActType, ObsType, ArrayType]
):
    """Includes the rendered frames of the sub-environments in the vector environment's observations.

    Same-step autoreset is not supported, as the final frame of an episode can't be rendered once its sub-environment
    has been reset. Instead, apply :class:`gymnasium.wrappers.AddRenderObservation` to each sub-environment.

    Example - Replace the observations with the rendered images:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, render_mode="rgb_array")
        >>> envs = AddRenderObservation(envs, render_only=True)
        >>> envs.single_observation_space
        Box(0, 255, (400, 600, 3), uint8)
        >>> obs, info = envs.reset(seed=123)
        >>> obs.shape
        (3, 400, 600, 3)
        >>> envs.close()

    Example - Add the rendered images to the original observations as a dictionary item:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, render_mode="rgb_array")
        >>> envs = AddRenderObservation(envs, render_only=False)
        >>> obs, info = envs.reset(seed=123)
        >>> obs["state"].shape
        (3, 4)
        >>> obs["pixels"].shape
        (3, 400, 600, 3)
        >>> envs.close()

    Change logs:
     * v1.5.0 - Initially added
    """

    def __init__(
        self,
        env: VectorEnv[ObsType, ActType, ArrayType],
        render_only: bool = True,
        render_key: str = "pixels",
        obs_key: str = "state",
    ) -> None:
        """Constructor for the add render observation wrapper.

        Args:
            env: The vector environment to wrap
            render_only: If ``True`` (default), the original observations are discarded and only the rendered frames are returned.
                If ``False``, the observations are a dictionary with both the original observations and the rendered frames.
            render_key: The dictionary key of the rendered frames. Defaults to "pixels"
            obs_key: The dictionary key of the original observations. Defaults to "state".
                Must differ from ``render_key`` when ``render_only=False`` and the
                original single observation space is not a :class:`spaces.Dict`.
        """
        super().__init__(env)

        if env.render_mode is None or env.render_mode == "human":
            raise ValueError(
                f"AddRenderObservation requires render_mode to be not None and not 'human', got {env.render_mode}"
            )
        env.reset()
        frames = env.render()
        if frames is None or not all(isinstance(frame, np.ndarray) for frame in frames):
            raise TypeError(
                "AddRenderObservation expects env.render() to return a numpy array for each sub-environment, "
                f"got {None if frames is None else [type(frame) for frame in frames]}"
            )

        self.render_only = render_only
        self.render_key = render_key
        self.obs_key = obs_key

        single_obs_space = env.single_observation_space
        obs_space = env.observation_space
        self._is_dict_obs = isinstance(single_obs_space, spaces.Dict)

        frame_space = spaces.Box(
            low=0, high=255, shape=np.shape(frames[0]), dtype=np.uint8
        )
        batched_frame_space = batch_space(frame_space, self.num_envs)

        if render_only:
            self.single_observation_space = frame_space
            self.observation_space = batched_frame_space
        elif isinstance(single_obs_space, spaces.Dict):
            assert isinstance(obs_space, spaces.Dict)
            if render_key in single_obs_space.spaces:
                raise ValueError(
                    f"AddRenderObservation render_key '{render_key}' already exists in the observation space"
                )

            self.single_observation_space = spaces.Dict(
                {render_key: frame_space, **single_obs_space.spaces},
                sort_keys=single_obs_space.sort_keys,
            )
            self.observation_space = spaces.Dict(
                {render_key: batched_frame_space, **obs_space.spaces},
                sort_keys=single_obs_space.sort_keys,
            )
        else:
            if render_key == obs_key:
                raise ValueError(
                    f"AddRenderObservation render_key and obs_key must be different, got {render_key!r} for both"
                )

            self.single_observation_space = spaces.Dict(
                {obs_key: single_obs_space, render_key: frame_space}
            )
            self.observation_space = spaces.Dict(
                {obs_key: obs_space, render_key: batched_frame_space}
            )

    def observations(self, observations: ObsType) -> WrapperObsType:
        """Replaces the observations with the rendered frames, or adds the frames to the observations."""
        frames = np.stack(cast("Sequence[np.ndarray]", self.env.render()))

        if self.render_only:
            new_observations = frames
        elif self._is_dict_obs:
            new_observations = {
                self.render_key: frames,
                **cast("dict[str, Any]", observations),
            }
        else:
            new_observations = {self.obs_key: observations, self.render_key: frames}
        return cast("WrapperObsType", new_observations)
