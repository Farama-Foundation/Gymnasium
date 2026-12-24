"""A collection of stateful observation wrappers.

* ``NormalizeObservation`` - Normalize the observations
"""

from __future__ import annotations

from typing import Any

import numpy as np

import gymnasium as gym
from gymnasium.core import ActType
from gymnasium.error import InvalidBound
from gymnasium.logger import warn
from gymnasium.spaces import Box
from gymnasium.vector.utils import batch_space
from gymnasium.vector.vector_env import (
    ArrayType,
    AutoresetMode,
    VectorEnv,
    VectorObservationWrapper,
    VectorWrapper,
)
from gymnasium.wrappers.utils import RunningMeanStd

__all__ = ["NormalizeObservation"]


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
