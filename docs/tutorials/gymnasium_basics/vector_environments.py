"""
Training with Vector Environments
=================================

A vector environment runs several copies of an environment and steps them together. This tutorial converts the
tabular Q-learning agent from :doc:`/tutorials/training_agents/blackjack_q_learning` to vector environments,
to show what changes in the training loop:

- ``reset`` and ``step`` work on batches rather than single values
- sub-environments reset themselves, so the loop counts steps rather than episodes
- episode statistics are collected across all the sub-environments

It then measures when running the sub-environments in parallel processes with
:class:`gymnasium.vector.AsyncVectorEnv` is faster than running them one after the other with
:class:`gymnasium.vector.SyncVectorEnv`.

Dependencies: ``pip install "gymnasium[box2d]" matplotlib``.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np

import gymnasium as gym
from gymnasium.wrappers.vector import RecordEpisodeStatistics

# %%
# Creating a vector environment
# -----------------------------
#
# ``gym.make_vec`` creates ``num_envs`` copies of a registered environment. There is nothing to add to the
# environment itself: any ``gymnasium.Env``, including your own, can be used in a vector environment.
#
# .. code:: py
#
#   envs = gym.make_vec("Blackjack-v1", num_envs=4, vectorization_mode="sync", sab=True)
#
#   envs.single_action_space  # Discrete(2)
#   envs.action_space         # MultiDiscrete([2 2 2 2])
#
# A vector environment has two versions of each space. ``single_action_space`` and ``single_observation_space`` are
# the spaces of one sub-environment, and ``action_space`` and ``observation_space`` are the batched spaces, which
# ``step`` takes and returns.
#
# The sub-environments don't have to be identical. To give each its own parameters, pass a list of functions that
# create them:
#
# .. code:: py
#
#   envs = gym.vector.SyncVectorEnv(
#       [
#           lambda: gym.make("Blackjack-v1", sab=True),
#           lambda: gym.make("Blackjack-v1", natural=True),
#       ]
#   )
#

# %%
# Stepping a batch
# ----------------
#
# Blackjack's observation is a tuple of the player's sum, the dealer's card and whether the player has a usable ace.
# The batched observation is a tuple of three arrays, with one element for each sub-environment.
#
# ``step`` takes one action for each sub-environment. The rewards, terminations and truncations are arrays too.
# In the first step below, the first two players hit (1) and the last two stick (0).
#


def step_a_batch() -> None:
    """Steps four Blackjack sub-environments twice and prints the results."""
    envs = gym.make_vec("Blackjack-v1", num_envs=4, vectorization_mode="sync", sab=True)

    obs, _ = envs.reset(seed=42)
    print(f"Reset\n  obs:          {obs}")

    obs, rewards, terminations, truncations, _ = envs.step(np.array([1, 1, 0, 0]))
    print(f"First step\n  obs:          {obs}")
    print(f"  rewards:      {rewards}")
    print(f"  terminations: {terminations}")
    print(f"  truncations:  {truncations}")

    obs, rewards, terminations, _, _ = envs.step(np.array([1, 1, 1, 1]))
    print(f"Second step\n  obs:          {obs}")
    print(f"  rewards:      {rewards}")
    print(f"  terminations: {terminations}")

    envs.close()


# %%
# Calling it prints:
#
# .. code:: text
#
#   Reset
#     obs:          (array([15, 17, 14, 17]), array([ 2,  7,  9, 10]), array([0, 1, 0, 0]))
#   First step
#     obs:          (array([25, 18, 14, 17]), array([ 2,  7,  9, 10]), array([0, 1, 0, 0]))
#     rewards:      [-1.  0. -1. -1.]
#     terminations: [ True False  True  True]
#     truncations:  [False False False False]
#   Second step
#     obs:          (array([ 5, 12, 10, 15]), array([ 2,  7,  2, 10]), array([0, 0, 0, 0]))
#     rewards:      [0. 0. 0. 0.]
#     terminations: [False False False False]
#

# %%
# Autoreset
# ---------
#
# The episodes end at different times, so there is no single point at which to call ``envs.reset()``. Instead, each
# sub-environment resets itself. By default, this happens on the step *after* its episode ends: that call to ``step``
# ignores the sub-environment's action and returns the first observation of the new episode with a reward of 0.
#
# In the output above, the first player went over 21 and the last two stuck, so their episodes ended on the first step.
# On the second step, they were reset and only the second player, whose episode was still running, was given a card.
#
# This affects learning: going from the last observation of one episode to the first observation of the next is not a
# real transition, and the agent must not learn from it. The training loop below keeps an ``autoreset`` array to skip
# these steps. See :doc:`/api/vector/autoreset` for the other autoreset modes.
#

# %%
# The training loop
# -----------------
#
# Compared to the loop for a single environment:
#
# - There is no loop over episodes with ``while not done`` inside it, only a loop over steps. Epsilon decays with the
#   number of steps for the same reason.
# - The Q-values are stored in an array rather than a dictionary. Indexing it with the batched observation gives the
#   action values of every sub-environment at once.
# - ``np.add.at`` applies the updates. Two sub-environments can be in the same state and take the same action, and
#   ``q_values[index] += ...`` would only keep one of their updates.
#


def train(
    envs: gym.vector.VectorEnv,
    num_steps: int,
    learning_rate: float = 0.01,
    discount_factor: float = 0.95,
    start_epsilon: float = 1.0,
    final_epsilon: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Trains a Q-learning agent for ``num_steps`` steps of the vector environment and returns its Q-values."""
    rng = np.random.default_rng(seed)
    envs.action_space.seed(seed)

    # one axis for each part of the observation, and one for the action
    q_values = np.zeros(
        [space.n for space in envs.single_observation_space]
        + [envs.single_action_space.n]
    )

    obs, _ = envs.reset(seed=seed)
    # the sub-environments that will ignore their action and reset on the next step
    autoreset = np.zeros(envs.num_envs, dtype=bool)

    for step in range(num_steps):
        # reduce the exploration over the first half of training
        epsilon = max(final_epsilon, start_epsilon * (1 - step / (num_steps / 2)))

        # epsilon-greedy, chosen separately for each sub-environment
        explore = rng.random(envs.num_envs) < epsilon
        greedy_actions = np.argmax(q_values[obs], axis=-1)
        actions = np.where(explore, envs.action_space.sample(), greedy_actions)

        next_obs, rewards, terminations, truncations, _ = envs.step(actions)

        # only bootstrap from the next observation if the episode has not terminated
        future_q_values = ~terminations * np.max(q_values[next_obs], axis=-1)
        temporal_difference = (
            rewards + discount_factor * future_q_values - q_values[(*obs, actions)]
        )

        # skip the sub-environments that were reset on this step
        valid = ~autoreset
        index = tuple(values[valid] for values in (*obs, actions))
        np.add.at(q_values, index, learning_rate * temporal_difference[valid])

        autoreset = terminations | truncations
        obs = next_obs

    return q_values


# %%
# Episode statistics
# ------------------
#
# The vector version of ``RecordEpisodeStatistics`` is in ``gymnasium.wrappers.vector``. It is used like the
# single-environment wrapper, except that ``return_queue`` and ``length_queue`` contain the episodes of all the
# sub-environments, in the order in which they ended.
#


def plot_returns(envs: RecordEpisodeStatistics, rolling_length: int = 2_000) -> None:
    """Plots the rolling average of the episode returns."""
    returns = np.convolve(
        np.array(envs.return_queue), np.ones(rolling_length) / rolling_length, "valid"
    )
    plt.figure(figsize=(8, 4))
    plt.plot(returns)
    plt.title(f"Blackjack-v1 with {envs.num_envs} sub-environments")
    plt.xlabel("Episode")
    plt.ylabel(f"Average return ({rolling_length:,} episodes)")
    plt.tight_layout()
    plt.show()


# %%
# Sync or async?
# --------------
#
# ``SyncVectorEnv`` steps its sub-environments one after the other in the main process. ``AsyncVectorEnv`` gives each
# its own process, so they can use several CPU cores, but on every step the actions and observations have to be passed
# between the processes. This is only worthwhile if stepping the environment takes longer than the communication.
#
# To see this, we time two environments: ``Blackjack-v1``, which only draws cards, and ``CarRacing-v3``, which
# simulates a car and draws a 96x96 image.
#


def steps_per_second(
    env_id: str, vectorization_mode: str, num_envs: int, num_steps: int
) -> float:
    """Returns how many sub-environment steps are run each second with random actions."""
    envs = gym.make_vec(
        env_id, num_envs=num_envs, vectorization_mode=vectorization_mode
    )
    envs.reset(seed=42)
    envs.action_space.seed(42)

    start_time = time.perf_counter()
    for _ in range(num_steps):
        envs.step(envs.action_space.sample())
    elapsed_time = time.perf_counter() - start_time

    envs.close()
    return num_envs * num_steps / elapsed_time


# %%
# Running it
# ----------
#
# ``AsyncVectorEnv`` starts new processes. Depending on your platform and Python version, each of them may import this
# script again, so the code that creates the vector environment must be inside ``if __name__ == "__main__":``.
# Otherwise, every process would try to start processes of its own.
#

if __name__ == "__main__":
    step_a_batch()

    # 30,000 steps of 8 sub-environments are around 100,000 episodes
    envs = gym.make_vec("Blackjack-v1", num_envs=8, vectorization_mode="sync", sab=True)
    envs = RecordEpisodeStatistics(envs, buffer_length=200_000)
    train(envs, num_steps=30_000)
    print(f"Finished episodes: {envs.episode_count:,}")
    print(
        f"Average return at the start: {np.mean(list(envs.return_queue)[:10_000]):.3f}"
    )
    print(
        f"Average return at the end:   {np.mean(list(envs.return_queue)[-10_000:]):.3f}"
    )
    plot_returns(envs)
    envs.close()

    for env_id, num_steps in [("Blackjack-v1", 2_000), ("CarRacing-v3", 200)]:
        for mode in ["sync", "async"]:
            speed = steps_per_second(env_id, mode, num_envs=4, num_steps=num_steps)
            print(f"{env_id} {mode:>5}: {speed:>9,.0f} steps per second")

# %%
# After the output of ``step_a_batch``, shown above, this prints:
#
# .. code:: text
#
#   Finished episodes: 99,457
#   Average return at the start: -0.335
#   Average return at the end:   -0.058
#   Blackjack-v1  sync:    73,601 steps per second
#   Blackjack-v1 async:    19,813 steps per second
#   CarRacing-v3  sync:       318 steps per second
#   CarRacing-v3 async:       904 steps per second
#
# .. image:: /_static/img/tutorials/vector_environments_blackjack_returns.png
#   :alt: The rolling average return rises from around -0.4 to around -0.05 over 100,000 episodes
#
# The speeds depend on your computer. Here, async is around four times slower for ``Blackjack-v1``, as passing the
# actions and observations takes longer than drawing cards. For ``CarRacing-v3``, where each step takes a few
# milliseconds, async with four sub-environments is almost three times faster.
#
# In general, start with ``SyncVectorEnv``, which is also easier to debug, and time both before using
# ``AsyncVectorEnv``. Having more sub-environments than CPU cores rarely helps, see the ``max_concurrency`` argument of
# ``AsyncVectorEnv`` if you need to.
#

# %%
# Next steps
# ----------
#
# - :doc:`/tutorials/training_agents/vector_a2c` trains neural networks with vector environments and randomizes the
#   parameters of the sub-environments.
# - :doc:`/api/vector` documents the vector environment API.
# - :doc:`/api/vector/wrappers` lists the wrappers for vector environments.
#
