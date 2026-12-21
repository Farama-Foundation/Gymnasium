"""
Handling Time Limits
====================

This tutorial explains how time limits should be correctly handled with `termination` and `truncation` signals.

The ``done`` signal received (in previous versions of OpenAI Gym < 0.26) from ``env.step`` indicated whether an episode has ended.
However, this signal did not distinguish whether the episode ended due to ``termination`` or ``truncation``.

Termination
-----------

Termination refers to the episode ending after reaching a terminal state that is defined as part of the environment
definition. Examples are - task success, task failure, robot falling down etc. Notably, this also includes episodes
ending in finite-horizon environments due to a time-limit inherent to the environment. Note that to preserve Markov
property, a representation of the remaining time must be present in the agent's observation in finite-horizon environments.
`(Reference) <https://arxiv.org/abs/1712.00378>`_

Truncation
----------

Truncation refers to the episode ending after an externally defined condition (that is outside the scope of the Markov
Decision Process). This could be a time-limit, a robot going out of bounds etc.

An infinite-horizon environment is an obvious example of where this is needed. We cannot wait forever for the episode
to complete, so we set a practical time-limit after which we forcibly halt the episode. The last state in this case is
not a terminal state since it has a non-zero transition probability of moving to another state as per the Markov
Decision Process that defines the RL problem. This is also different from time-limits in finite horizon environments
as the agent in this case has no idea about this time-limit.
"""

# %%
# Importance in learning code
# ---------------------------
# Bootstrapping (using one or more estimated values of a variable to update estimates of the same variable) is a key
# aspect of Reinforcement Learning. A value function will tell you how much discounted reward you will get from a
# particular state if you follow a given policy. When an episode stops at any given point, by looking at the value of
# the final state, the agent is able to estimate how much discounted reward could have been obtained if the episode has
# continued. This is an example of handling truncation.
#
# More formally, a common example of bootstrapping in RL is updating the estimate of the Q-value function,
#
# .. math::
#   Q_{target}(o_t, a_t) = r_t + \gamma \cdot \max_{a} Q(o_{t+1}, a)
#
#
# In classical RL, the new ``Q`` estimate is a weighted average of the previous ``Q`` estimate and ``Q_target`` while in Deep
# Q-Learning, the error between ``Q_target`` and the previous ``Q`` estimate is minimized.
#
# However, at the terminal state, bootstrapping is not done,
#
# .. math::
#   Q_{target}(o_t, a_t) = r_t
#
# This is where the distinction between termination and truncation becomes important. When an episode ends due to
# termination we don't bootstrap, when it ends due to truncation, we bootstrap.
#
# In code written for OpenAI Gym < v0.26, the ``done`` signal is frequently used to determine whether to bootstrap or
# not. However, this is incorrect since it does not differentiate between termination and truncation.
#
# A simple example with value functions is shown below. This is an illustrative example and not part of any specific
# algorithm. In *CartPole*, the reward is 1 for every step that the pole is balanced, so with ``gamma = 0.9`` the value of
# a state from which the pole could be balanced forever is ``1 / (1 - 0.9) = 10``. We use this as a stand-in for a learned
# value function, and compare an episode that ends because the pole falls with one that is cut short by a time limit of
# 5 steps:

import numpy as np

import gymnasium as gym
from gymnasium.vector import AutoresetMode

gamma = 0.9


def value_function(obs):
    """A stand-in for a learned value function, which estimates 10 for every observation."""
    return np.full(obs.shape[:-1], 10.0)


def last_step(env):
    """Always pushes the cart to the right, returning the last step of the episode."""
    env.reset(seed=42)
    while True:
        obs, reward, terminated, truncated, info = env.step(1)
        if terminated or truncated:
            return obs, reward, terminated, truncated


fallen = last_step(gym.make("CartPole-v1"))
time_limit = last_step(gym.make("CartPole-v1", max_episode_steps=5))

for obs, reward, terminated, truncated in (fallen, time_limit):
    done = terminated or truncated
    # INCORRECT
    vf_target = reward + gamma * (1 - done) * value_function(obs)
    print(f"{terminated=}, {truncated=}, {vf_target=:.1f}")

# %%
# The target is 1 in both cases. This is correct when the pole has fallen, as there are no more rewards to collect, but
# incorrect for the episode ending due to a truncation, where bootstrapping needs to happen but it doesn't.

# %%
# Solution
# ----------
#
# Gymnasium's ``env.step`` API (and OpenAI Gym's from v0.26) returns both termination and truncation information explicitly.
# In previous versions of OpenAI Gym, truncation information was supplied through the info key ``TimeLimit.truncated``
# (for these versions, use ``terminated = done and not info.get("TimeLimit.truncated", False)``).
# The correct way to handle terminations and truncations now is to use only ``terminated``:

for obs, reward, terminated, truncated in (fallen, time_limit):
    vf_target = reward + gamma * (1 - terminated) * value_function(obs)
    print(f"{terminated=}, {truncated=}, {vf_target=:.1f}")

# %%
# The target is still 1 when the pole has fallen, but it is now 10 when the episode was truncated, matching the value of
# balancing the pole forever.

# %%
# Vector environments
# -------------------
#
# With a vector environment, by default each sub-environment resets automatically when its episode ends, so the observation
# needed to bootstrap a truncated episode depends on the autoreset mode
# (``gymnasium.vector.AutoresetMode``, readable from ``envs.metadata["autoreset_mode"]``, see :doc:`/api/vector/autoreset`):
#
# - ``NEXT_STEP`` (the default): the step on which the episode ends returns the final observation as usual, so
#   the next state's value can be computed from ``next_obs``. The *following* call to ``step`` resets that
#   sub-environment and ignores its action; this autoreset step is not a real transition and should be masked out
#   of the update (see :doc:`/tutorials/training_agents/vector_a2c`).
# - ``SAME_STEP``: the sub-environment is reset within the same step, so ``next_obs`` is already the first
#   observation of the next episode. The final observation is in ``info["final_obs"]``, for the sub-environments
#   where ``info["_final_obs"]`` is ``True``.
# - ``DISABLED``: no sub-environment is reset automatically. The step on which the episode ends returns the final
#   observation, so the next state's value can be computed from ``next_obs``, then you must reset the finished sub-environments
#   with ``envs.reset(options={"reset_mask": np.logical_or(terminated, truncated)})`` before the next ``step``.
#
# For example, to compute the targets with the ``SAME_STEP`` autoreset mode:

envs = gym.make_vec(
    "CartPole-v1",
    num_envs=2,
    vectorization_mode="sync",
    vector_kwargs={"autoreset_mode": AutoresetMode.SAME_STEP},
    max_episode_steps=5,
)
obs, info = envs.reset(seed=42)
for _ in range(5):
    actions = np.array([0, 1])  # replace with your policy
    next_obs, reward, terminated, truncated, info = envs.step(actions)

    # `next_obs` is the first observation of the next episode for sub-environments that ended, use the final observation
    bootstrap_obs = next_obs.copy()
    if "final_obs" in info:
        for i in np.where(info["_final_obs"])[0]:
            bootstrap_obs[i] = info["final_obs"][i]

    vf_target = reward + gamma * (1 - terminated) * value_function(bootstrap_obs)
    obs = next_obs

print(f"{terminated=}, {truncated=}, {vf_target=}")
envs.close()
