"""A collection of wrappers for modifying the action with an internal state.

* ``StickyAction`` - Randomly repeats the previous action of each sub-environment
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

import gymnasium as gym
from gymnasium.core import ActType, ObsType
from gymnasium.error import InvalidBound, InvalidProbability
from gymnasium.utils import seeding
from gymnasium.vector.utils import concatenate, create_empty_array, iterate
from gymnasium.vector.vector_env import (
    ArrayType,
    AutoresetMode,
    VectorActionWrapper,
    VectorEnv,
)

__all__ = ["StickyAction"]


class StickyAction(
    VectorActionWrapper[ObsType, ActType, ActType, ArrayType],
    gym.utils.RecordConstructorArgs,
):
    """Adds a probability that the previous action is repeated, independently for each sub-environment.

    This wrapper follows the implementation proposed by `Machado et al., 2018 <https://arxiv.org/pdf/1709.06009.pdf>`_
    in Section 5.2 on page 12, and adds the possibility to repeat the action for
    more than one step.

    The first action of an episode is never replaced, as repeats don't carry over when a sub-environment is reset.

    Note:
        The repeats are sampled from the wrapper's own random number generators, one for each sub-environment, seeded with
        ``reset(seed=...)``. As :class:`gymnasium.wrappers.StickyAction` uses the environment's ``np_random``, the two
        versions can repeat different actions for the same seed.

    Example:
        >>> import gymnasium as gym
        >>> import numpy as np
        >>> envs = gym.make_vec("CartPole-v1", num_envs=3)
        >>> envs = StickyAction(envs, repeat_action_probability=0.5)
        >>> _ = envs.reset(seed=123)
        >>> envs.actions(np.array([0, 0, 0]))
        array([0, 0, 0])
        >>> envs.actions(np.array([1, 1, 1]))
        array([1, 1, 1])
        >>> envs.actions(np.array([0, 0, 0]))  # the first and last sub-environments repeat their previous action
        array([1, 0, 1])
        >>> envs.close()

    Change logs:
     * v1.5.0 - Initially added
    """

    def __init__(
        self,
        env: VectorEnv[ObsType, ActType, ArrayType],
        repeat_action_probability: float,
        repeat_action_duration: int | tuple[int, int] = 1,
    ) -> None:
        """Initialize StickyAction wrapper.

        Args:
            env (VectorEnv): the wrapped vector environment,
            repeat_action_probability (int | float): a probability of repeating the old action,
            repeat_action_duration (int | tuple[int, int]): the number of steps
                the action is repeated. It can be either an int (for deterministic
                repeats) or a tuple[int, int] for a range of stochastic number of repeats.
        """
        if not 0 <= repeat_action_probability < 1:
            raise InvalidProbability(
                f"`repeat_action_probability` should be in the interval [0,1). Received {repeat_action_probability}"
            )

        if isinstance(repeat_action_duration, int):
            duration_range = (repeat_action_duration, repeat_action_duration)
        else:
            duration_range = repeat_action_duration

        if not isinstance(duration_range, tuple) or len(duration_range) != 2:
            raise ValueError(
                f"`repeat_action_duration` should be either an integer or a tuple of two integers. Received {duration_range}"
            )
        elif duration_range[0] > duration_range[1]:
            raise InvalidBound(
                f"`repeat_action_duration` is not a valid bound. Received {duration_range}"
            )
        elif duration_range[0] < 1:
            raise ValueError(
                f"`repeat_action_duration` should be larger or equal than 1. Received {duration_range}"
            )

        gym.utils.RecordConstructorArgs.__init__(
            self,
            repeat_action_probability=repeat_action_probability,
            repeat_action_duration=repeat_action_duration,
        )
        VectorActionWrapper.__init__(self, env)

        self.repeat_action_probability = repeat_action_probability
        self.repeat_action_duration_range = duration_range

        self.last_actions: list[Any] = [None] * self.num_envs
        self.repeats_remaining = np.zeros(self.num_envs, dtype=np.int64)

        self._sticky_rngs = [seeding.np_random()[0] for _ in range(self.num_envs)]
        self._prev_dones = np.zeros(self.num_envs, dtype=np.bool_)
        self._autoreset_mode = self.env.metadata.get(
            "autoreset_mode", AutoresetMode.NEXT_STEP
        )

    def reset(
        self,
        *,
        seed: int | list[int | None] | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        """Resets the environment and forgets the previous action of the reset sub-environments."""
        if options is not None and "reset_mask" in options:
            reset_mask = options["reset_mask"]
        else:
            reset_mask = np.ones(self.num_envs, dtype=np.bool_)

        result = self.env.reset(seed=seed, options=options)

        self._forget_actions(reset_mask)
        self._prev_dones[reset_mask] = False
        if seed is not None:
            # The same seeds as `SyncVectorEnv` and `AsyncVectorEnv` use for the sub-environments
            seeds = (
                [seed + i for i in range(self.num_envs)]
                if isinstance(seed, int)
                else seed
            )
            for i in np.flatnonzero(reset_mask):
                if seeds[i] is not None:
                    self._sticky_rngs[i], _ = seeding.np_random(seeds[i])

        return result

    def step(
        self, actions: ActType
    ) -> tuple[ObsType, ArrayType, ArrayType, ArrayType, dict[str, Any]]:
        """Steps through the environment, forgetting the previous action of sub-environments whose episode ended."""
        obs, rewards, terminations, truncations, infos = super().step(actions)

        dones = np.logical_or(terminations, truncations)
        if self._autoreset_mode == AutoresetMode.NEXT_STEP:
            # The action given on the autoreset step isn't executed, so it can't be repeated either
            self._forget_actions(np.logical_or(dones, self._prev_dones))
        else:
            self._forget_actions(dones)
        self._prev_dones = np.array(dones)

        return obs, rewards, terminations, truncations, infos

    def actions(self, actions: ActType) -> ActType:
        """Replaces the actions of the sub-environments that repeat their previous action."""
        executed_actions = []
        for i, action in enumerate(iterate(self.action_space, actions)):
            rng, last_action = self._sticky_rngs[i], self.last_actions[i]
            # start a new series of repeats, randomly sampling its duration
            if (
                self.repeats_remaining[i] == 0
                and last_action is not None
                and rng.uniform() < self.repeat_action_probability
            ):
                low, high = self.repeat_action_duration_range
                self.repeats_remaining[i] = rng.integers(low, high + 1)

            if self.repeats_remaining[i] > 0:
                action = last_action
                self.repeats_remaining[i] -= 1
            executed_actions.append(action)

        # Copies the actions, such that the caller can reuse its array without changing `last_actions`
        batched_actions = concatenate(
            self.single_action_space,
            executed_actions,
            create_empty_array(self.single_action_space, n=self.num_envs),
        )
        self.last_actions = list(iterate(self.action_space, batched_actions))
        return cast("ActType", batched_actions)

    def _forget_actions(self, mask: np.ndarray) -> None:
        """Clears the previous action and remaining repeats of the masked sub-environments."""
        self.repeats_remaining[mask] = 0
        for i in np.flatnonzero(mask):
            self.last_actions[i] = None
