"""A collection of stateful observation wrappers.

* ``DelayObservation`` - A wrapper for delaying the returned observation
* ``NormalizeObservation`` - Normalize the observations
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any, Final, cast

import numpy as np

import gymnasium as gym
from gymnasium.core import ActType, ObsType
from gymnasium.error import InvalidBound
from gymnasium.logger import warn
from gymnasium.spaces import (
    Box,
    Dict,
    Discrete,
    MultiBinary,
    MultiDiscrete,
    Space,
    Tuple,
)
from gymnasium.vector.utils import batch_space, concatenate, create_empty_array, iterate
from gymnasium.vector.vector_env import (
    ArrayType,
    AutoresetMode,
    VectorEnv,
    VectorObservationWrapper,
    VectorWrapper,
)
from gymnasium.wrappers.utils import RunningMeanStd, create_zero_array

__all__ = ["DelayObservation", "NormalizeObservation"]


def _is_array_backed_space(space: Space[Any]) -> bool:
    """Returns True if ``concatenate`` copies every leaf into ``out`` without aliasing ``items``."""
    if isinstance(space, (Box, Discrete, MultiDiscrete, MultiBinary)):
        return True
    if isinstance(space, Tuple):
        return all(_is_array_backed_space(subspace) for subspace in space.spaces)
    if isinstance(space, Dict):
        return all(
            _is_array_backed_space(subspace) for subspace in space.spaces.values()
        )
    return False


def _copy_observation(observation: Any) -> Any:
    """Returns an isolated copy of a single-environment observation."""
    if isinstance(observation, np.ndarray):
        return observation.copy()
    return deepcopy(observation)


class DelayObservation(
    VectorObservationWrapper[ObsType, ActType, ObsType, np.ndarray],
    gym.utils.RecordConstructorArgs,
):
    """Adds a delay to the returned observation from each sub-environment.

    Before reaching the :attr:`delay` number of timesteps within an episode, returned observations for that
    sub-environment are zero arrays with the same shape and dtype as :attr:`single_observation_space`.

    Vector version of :class:`gymnasium.wrappers.DelayObservation`.

    Example:
        >>> import gymnasium as gym
        >>> from gymnasium.wrappers.vector import DelayObservation
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> obs
        array([[ 0.01823519, -0.0446179 , -0.02796401, -0.03156282],
               [ 0.02852531,  0.02858594,  0.0469136 ,  0.02480598],
               [ 0.03517495, -0.000635  , -0.01098382, -0.03203924]],
              dtype=float32)
        >>> envs = DelayObservation(envs, delay=2)
        >>> obs, info = envs.reset(seed=123)
        >>> obs
        array([[0., 0., 0., 0.],
               [0., 0., 0., 0.],
               [0., 0., 0., 0.]], dtype=float32)
        >>> _ = envs.action_space.seed(123)
        >>> obs, *_ = envs.step(envs.action_space.sample())
        >>> obs
        array([[0., 0., 0., 0.],
               [0., 0., 0., 0.],
               [0., 0., 0., 0.]], dtype=float32)
        >>> obs, *_ = envs.step(envs.action_space.sample())
        >>> obs
        array([[ 0.01823519, -0.0446179 , -0.02796401, -0.03156282],
               [ 0.02852531,  0.02858594,  0.0469136 ,  0.02480598],
               [ 0.03517495, -0.000635  , -0.01098382, -0.03203924]],
              dtype=float32)
        >>> envs.close()
    """

    autoreset_mode: AutoresetMode

    def __init__(
        self,
        env: VectorEnv[ObsType, ActType, np.ndarray],
        delay: int,
    ) -> None:
        """Initialises the vector DelayObservation wrapper with an integer delay.

        Args:
            env: The vector environment to wrap.
            delay: The number of timesteps to delay observations.
        """
        if not np.issubdtype(type(delay), np.integer):
            raise TypeError(
                f"The delay is expected to be an integer, actual type: {type(delay)}"
            )
        if not 0 <= delay:
            raise ValueError(
                f"The delay needs to be greater than or equal to zero, actual value: {delay}"
            )

        gym.utils.RecordConstructorArgs.__init__(self, delay=delay)
        # Skips `VectorObservationWrapper.__init__` as it rejects same-step autoreset, supported by `step` delaying `info["final_obs"]`
        VectorWrapper.__init__(self, env)

        if "autoreset_mode" not in self.env.metadata:
            warn(
                f"Vector environment ({self.env}) is missing `autoreset_mode` metadata key."
            )
            self.autoreset_mode = AutoresetMode.NEXT_STEP
        else:
            if not isinstance(self.env.metadata["autoreset_mode"], AutoresetMode):
                raise TypeError(
                    f"Expected env.metadata['autoreset_mode'] to be an AutoresetMode, got {type(self.env.metadata['autoreset_mode'])}"
                )
            self.autoreset_mode = self.env.metadata["autoreset_mode"]

        self.delay: Final[int] = int(delay)
        self.observation_queues: Final[tuple[deque[Any], ...]] = tuple(
            deque() for _ in range(self.num_envs)
        )
        self._zero_obs: Final[Any] = create_zero_array(self.single_observation_space)
        self._last_obs: list[Any] = [
            _copy_observation(self._zero_obs) for _ in range(self.num_envs)
        ]
        self._autoreset_envs: np.ndarray = np.zeros((self.num_envs,), dtype=np.bool_)
        self._is_array_backed: Final[bool] = _is_array_backed_space(
            self.single_observation_space
        )

    def _delay_observation(self, env_idx: int, observation: Any) -> Any:
        """Pushes an observation into a sub-environment queue and returns the delayed observation."""
        queue = self.observation_queues[env_idx]
        queue.append(_copy_observation(observation))

        if len(queue) > self.delay:
            return queue.popleft()
        return _copy_observation(self._zero_obs)

    def _concatenate_last_obs(self) -> ObsType:
        """Concatenates the latest delayed sub-environment observations into a batched observation."""
        out = create_empty_array(
            self.single_observation_space, n=self.num_envs, fn=np.empty
        )
        batched = concatenate(self.single_observation_space, self._last_obs, out)
        if self._is_array_backed:
            return cast("ObsType", batched)
        return cast("ObsType", deepcopy(batched))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        """Resets the environment, clearing the observation queues for the reset sub-environments."""
        observations, infos = self.env.reset(seed=seed, options=options)

        if options is not None and "reset_mask" in options:
            reset_mask = options["reset_mask"]
            self._autoreset_envs[reset_mask] = False
            for i, (sub_obs, env_reset) in enumerate(
                zip(
                    iterate(self.observation_space, observations),
                    reset_mask,
                    strict=True,
                )
            ):
                if env_reset:
                    self.observation_queues[i].clear()
                    self._last_obs[i] = self._delay_observation(i, sub_obs)
            return self._concatenate_last_obs(), infos

        self._autoreset_envs[:] = False
        for queue in self.observation_queues:
            queue.clear()
        return self.observations(observations), infos

    def step(
        self, actions: ActType
    ) -> tuple[ObsType, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Steps through the environment, returning delayed observations and updating per-environment queues."""
        observations, rewards, terminations, truncations, infos = self.env.step(actions)

        if self.autoreset_mode == AutoresetMode.NEXT_STEP:
            for i, autoreset in enumerate(self._autoreset_envs):
                if autoreset:
                    self.observation_queues[i].clear()
            delayed_observations = self.observations(observations)
            self._autoreset_envs = np.logical_or(terminations, truncations)
        elif self.autoreset_mode == AutoresetMode.SAME_STEP:
            dones = np.logical_or(terminations, truncations)
            if "final_obs" in infos:
                final_obs = infos["final_obs"]
                for i, has_final_obs in enumerate(infos["_final_obs"]):
                    if has_final_obs:
                        final_obs[i] = self._delay_observation(i, final_obs[i])
            for i, done in enumerate(dones):
                if done:
                    self.observation_queues[i].clear()
            delayed_observations = self.observations(observations)
        elif self.autoreset_mode == AutoresetMode.DISABLED:
            delayed_observations = self.observations(observations)
        else:
            raise ValueError(f"Unexpected autoreset mode, {self.autoreset_mode}")

        return delayed_observations, rewards, terminations, truncations, infos

    def observations(self, observations: ObsType) -> ObsType:
        """Pushes each sub-environment observation into its delay queue and returns the delayed batch.

        Note:
            Calling this method directly advances every sub-environment's delay queue.
        """
        for i, sub_obs in enumerate(iterate(self.observation_space, observations)):
            self._last_obs[i] = self._delay_observation(i, sub_obs)
        return self._concatenate_last_obs()


class NormalizeObservation(
    VectorObservationWrapper[np.ndarray, ActType, np.ndarray, ArrayType],
    gym.utils.RecordConstructorArgs,
):
    """This wrapper will normalize observations s.t. each coordinate is centered with unit variance.

    The property `_update_running_mean` allows to freeze/continue the running mean calculation of the observation
    statistics. If `True` (default), the `RunningMeanStd` will get updated every step and reset call.
    If `False`, the calculated statistics are used but not updated anymore; this may be used during evaluation.

    Note:
        The normalization depends on past trajectories and observations will not be normalized correctly if the wrapper was
        newly instantiated or the policy was changed recently.

    Note:
        For same-step autoreset, ``info["final_obs"]`` is normalized and included in the statistics before the
        step's observations, matching the update order of :class:`gymnasium.wrappers.NormalizeObservation`.
        Partial resets (``reset_mask`` with any ``False`` values) are not supported for disabled autoreset.

    Example without the normalize observation wrapper:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> obs, info = envs.reset(seed=123)
        >>> _ = envs.action_space.seed(123)
        >>> for _ in range(100):
        ...     obs, *_ = envs.step(envs.action_space.sample())
        >>> np.mean(obs)
        np.float32(0.024251968)
        >>> np.std(obs)
        np.float32(0.62259156)
        >>> envs.close()

    Example with the normalize observation wrapper:
        >>> import gymnasium as gym
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3, vectorization_mode="sync")
        >>> envs = NormalizeObservation(envs)
        >>> obs, info = envs.reset(seed=123)
        >>> _ = envs.action_space.seed(123)
        >>> for _ in range(100):
        ...     obs, *_ = envs.step(envs.action_space.sample())
        >>> np.mean(obs)
        np.float32(-0.2359734)
        >>> np.std(obs)
        np.float32(1.1938739)
        >>> envs.close()
    """

    single_observation_space: Box  # f32
    observation_space: Box  # f32
    obs_rms: RunningMeanStd  # f32 by default
    epsilon: float
    _update_running_mean: bool

    autoreset_mode: AutoresetMode

    def __init__(
        self,
        env: VectorEnv[np.ndarray, ActType, ArrayType],
        epsilon: float = 1e-8,
        rms_dtype: type[np.floating] | np.dtype = np.float32,
    ) -> None:
        """This wrapper will normalize observations s.t. each coordinate is centered with unit variance.

        Args:
            env (Env): The environment to apply the wrapper
            epsilon: A stability parameter that is used when scaling the observations.
            rms_dtype: The initial dtype of the running mean and variance in :attr:`obs_rms`. With ``np.float32`` observations,
                ``np.float32`` statistics stop changing after many steps, and ``np.float64`` statistics keep the precision.
                ``np.float64`` observations always give ``np.float64`` statistics.

        Raises:
            InvalidBound: If ``epsilon`` is not finite and strictly positive.
        """
        # `epsilon` is added under the square root to keep the division away from
        # zero, so a non-positive value defeats its purpose and, once it exceeds
        # the variance, silently turns every normalized observation into NaN.
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise InvalidBound(
                f"`epsilon` should be strictly positive and finite. Received {epsilon}"
            )

        # Records the dtype's string form, as NumPy types are not json serialisable for `EnvSpec.to_json`
        gym.utils.RecordConstructorArgs.__init__(
            self, epsilon=epsilon, rms_dtype=str(np.dtype(rms_dtype))
        )
        # Skips `VectorObservationWrapper.__init__` as it rejects same-step autoreset, supported by `step` normalizing `info["final_obs"]`
        VectorWrapper.__init__(self, env)

        if "autoreset_mode" not in self.env.metadata:
            warn(
                f"{self} is missing `autoreset_mode` data. Assuming that the vector environment it follows the `NextStep` autoreset api or autoreset is disabled. Read https://farama.org/Vector-Autoreset-Mode for more details."
            )
            self.autoreset_mode = AutoresetMode.NEXT_STEP
        else:
            if not isinstance(self.env.metadata["autoreset_mode"], AutoresetMode):
                raise TypeError(
                    f"Expected env.metadata['autoreset_mode'] to be an AutoresetMode, got {type(self.env.metadata['autoreset_mode'])}"
                )
            self.autoreset_mode = self.env.metadata["autoreset_mode"]

        new_single_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=self.single_observation_space.shape,
            dtype=np.float32,
        )
        self.single_observation_space = new_single_space
        # TODO: remove ignore comment once `ty` supports `@single_dispatch`
        self.observation_space = batch_space(new_single_space, self.num_envs)  # ty:ignore[invalid-assignment]

        self.obs_rms = RunningMeanStd(
            shape=self.single_observation_space.shape,
            dtype=rms_dtype,
        )
        self.epsilon = epsilon
        self._update_running_mean = True

    @property
    def update_running_mean(self) -> bool:
        """Property to freeze/continue the running mean calculation of the observation statistics."""
        return self._update_running_mean

    @update_running_mean.setter
    def update_running_mean(self, setting: bool) -> None:
        """Sets the property to freeze/continue the running mean calculation of the observation statistics."""
        self._update_running_mean = setting

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset function for `NormalizeObservationWrapper` which is disabled for partial resets."""
        if options is not None and "reset_mask" in options:
            if not np.all(options["reset_mask"]):
                raise ValueError(
                    "NormalizeObservation does not support partial resets. The 'reset_mask' must contain all True values."
                )
        return super().reset(seed=seed, options=options)

    def step(
        self, actions: ActType
    ) -> tuple[np.ndarray, ArrayType, ArrayType, ArrayType, dict[str, Any]]:
        """Steps through the environment, for same-step autoreset normalizing ``info["final_obs"]`` before the observations."""
        observations, rewards, terminations, truncations, infos = self.env.step(actions)

        if self.autoreset_mode == AutoresetMode.SAME_STEP and "final_obs" in infos:
            # The final observations occur before the reset observations within the step, therefore, are normalized first
            final_obs_mask = infos["_final_obs"]
            final_obs = infos["final_obs"]
            normalized_final_obs = self.observations(
                np.stack(final_obs[final_obs_mask])
            )
            for i, normalized_obs in zip(
                np.flatnonzero(final_obs_mask), normalized_final_obs, strict=True
            ):
                final_obs[i] = normalized_obs

        return (
            self.observations(observations),
            rewards,
            terminations,
            truncations,
            infos,
        )

    def observations(
        self, observations: np.ndarray[tuple[int], np.dtype[np.floating]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
        """Defines the vector observation normalization function.

        Args:
            observations: A vector observation from the environment

        Returns:
            the normalized observation
        """
        if self._update_running_mean:
            self.obs_rms.update(observations)
        return (
            (observations - self.obs_rms.mean)
            / np.sqrt(self.obs_rms.var + self.epsilon)
        ).astype(np.float32)
