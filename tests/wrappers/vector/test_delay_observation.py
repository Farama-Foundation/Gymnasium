"""Test suite for vector DelayObservation wrapper."""

from __future__ import annotations

import re

import numpy as np
import pytest

import gymnasium as gym
from gymnasium import spaces, wrappers
from gymnasium.utils.env_checker import data_equivalence
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from gymnasium.vector.utils import concatenate, create_empty_array
from gymnasium.wrappers.utils import create_zero_array
from tests.spaces.utils import TESTING_SPACES, TESTING_SPACES_IDS
from tests.testing_env import GenericTestEnv
from tests.wrappers.utils import SEED
from tests.wrappers.vector.utils import (
    check_vector_wrapper_equivalence,
    make_staggered_vector_env,
)


@pytest.mark.parametrize("space", TESTING_SPACES, ids=TESTING_SPACES_IDS)
def test_env_obs(space, num_envs: int = 3, delay: int = 3, extra_steps: int = 4):
    """Tests vector DelayObservation across all supported observation spaces."""
    raw_env = SyncVectorEnv(
        [lambda s=space: GenericTestEnv(observation_space=s) for _ in range(num_envs)]
    )
    raw_env.action_space.seed(SEED)
    obs, _ = raw_env.reset(seed=SEED)

    undelayed_obs = [obs]
    for _ in range(delay + extra_steps):
        obs, _, _, _, _ = raw_env.step(raw_env.action_space.sample())
        undelayed_obs.append(obs)
    raw_env.close()

    vec_env = wrappers.vector.DelayObservation(
        SyncVectorEnv(
            [
                lambda s=space: GenericTestEnv(observation_space=s)
                for _ in range(num_envs)
            ]
        ),
        delay=delay,
    )
    zero_single = create_zero_array(vec_env.single_observation_space)
    expected_zero_obs = concatenate(
        vec_env.single_observation_space,
        [zero_single for _ in range(num_envs)],
        create_empty_array(vec_env.single_observation_space, n=num_envs),
    )

    vec_env.action_space.seed(SEED)
    obs, _ = vec_env.reset(seed=SEED)
    assert data_equivalence(obs, expected_zero_obs)
    assert obs in vec_env.observation_space

    delayed_obs = [obs]
    for i in range(delay + extra_steps):
        obs, _, _, _, _ = vec_env.step(vec_env.action_space.sample())
        delayed_obs.append(obs)
        assert obs in vec_env.observation_space

        if i < delay - 1:
            assert data_equivalence(obs, expected_zero_obs)

    assert data_equivalence(delayed_obs[delay:], undelayed_obs[:-delay])
    vec_env.close()


@pytest.mark.parametrize("delay", [0, 1, 2, 3, 4])
def test_delay_values(delay: int, num_envs: int = 3):
    """Tests delay values including zero delay."""
    raw_env = gym.make_vec("CartPole-v1", num_envs=num_envs, vectorization_mode="sync")
    first_obs, _ = raw_env.reset(seed=123)
    raw_env.close()

    vec_env = wrappers.vector.DelayObservation(
        gym.make_vec("CartPole-v1", num_envs=num_envs, vectorization_mode="sync"),
        delay=delay,
    )
    zero_obs = np.zeros_like(first_obs)
    vec_env.action_space.seed(123)
    obs, _ = vec_env.reset(seed=123)

    if delay == 0:
        assert data_equivalence(obs, first_obs)
    else:
        assert data_equivalence(obs, zero_obs)
        for _ in range(delay - 1):
            obs, _, _, _, _ = vec_env.step(vec_env.action_space.sample())
            assert data_equivalence(obs, zero_obs)

        obs, _, _, _, _ = vec_env.step(vec_env.action_space.sample())
        assert data_equivalence(obs, first_obs)

    vec_env.close()


@pytest.mark.parametrize("autoreset_mode", list(AutoresetMode))
@pytest.mark.parametrize("delay", [0, 1, 3])
def test_equivalence_with_wrapper_delays(
    autoreset_mode: AutoresetMode,
    delay: int,
    num_envs: int = 3,
):
    """Checks equivalence between vector DelayObservation and per-env DelayObservation across autoreset modes and delays."""
    check_vector_wrapper_equivalence(
        autoreset_mode=autoreset_mode,
        num_envs=num_envs,
        env_id="CartPole-v1",
        vector_wrapper=wrappers.vector.DelayObservation,
        vector_kwargs={"delay": delay},
        env_wrapper=wrappers.DelayObservation,
        env_kwargs={"delay": delay},
    )


@pytest.mark.parametrize("autoreset_mode", list(AutoresetMode))
def test_async_vector_env_equivalence(autoreset_mode: AutoresetMode):
    """Checks vector DelayObservation matches per-env DelayObservation on AsyncVectorEnv."""
    check_vector_wrapper_equivalence(
        autoreset_mode=autoreset_mode,
        num_envs=2,
        env_id="CartPole-v1",
        vector_wrapper=wrappers.vector.DelayObservation,
        vector_kwargs={"delay": 2},
        env_wrapper=wrappers.DelayObservation,
        env_kwargs={"delay": 2},
        vectorization_mode="async",
        num_steps=30,
    )


def test_same_step_short_episodes():
    """Tests SAME_STEP autoreset when episodes are shorter than the delay."""
    vec_env = wrappers.vector.DelayObservation(
        make_staggered_vector_env(
            "CartPole-v1",
            num_envs=2,
            autoreset_mode=AutoresetMode.SAME_STEP,
            episode_lengths=(1, 2),
        ),
        delay=3,
    )
    per_env = make_staggered_vector_env(
        "CartPole-v1",
        num_envs=2,
        autoreset_mode=AutoresetMode.SAME_STEP,
        wrappers=(lambda env: wrappers.DelayObservation(env, delay=3),),
        episode_lengths=(1, 2),
    )

    vec_obs, vec_info = vec_env.reset(seed=123)
    per_obs, per_info = per_env.reset(seed=123)
    assert data_equivalence(vec_obs, per_obs)
    assert data_equivalence(vec_info, per_info)

    vec_env.action_space.seed(123)
    for _ in range(10):
        action = vec_env.action_space.sample()
        assert data_equivalence(vec_env.step(action), per_env.step(action))

    vec_env.close()
    per_env.close()


def test_copy_false_does_not_alias_queued_observations():
    """Queued observations must not be overwritten when the wrapped vector env reuses its output buffer."""
    raw_env = SyncVectorEnv(
        [lambda: gym.make("CartPole-v1") for _ in range(2)], copy=True
    )
    raw_env.action_space.seed(123)
    expected = [raw_env.reset(seed=123)[0]]
    actions = []
    for _ in range(5):
        action = raw_env.action_space.sample()
        actions.append(action)
        expected.append(raw_env.step(action)[0])
    raw_env.close()

    vec_env = wrappers.vector.DelayObservation(
        SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(2)], copy=False),
        delay=2,
    )
    observed = [vec_env.reset(seed=123)[0]]
    for action in actions:
        observed.append(vec_env.step(action)[0])
    vec_env.close()

    assert data_equivalence(observed[2:], expected[:-2])


def test_next_step_manual_reset_clears_pending_autoreset():
    """Tests full and partial manual resets after a NEXT_STEP episode end."""
    episode_lengths = (2, 4)

    for partial_reset in (False, True):
        vec_env = wrappers.vector.DelayObservation(
            make_staggered_vector_env(
                "CartPole-v1",
                num_envs=2,
                autoreset_mode=AutoresetMode.NEXT_STEP,
                episode_lengths=episode_lengths,
            ),
            delay=2,
        )
        per_env = make_staggered_vector_env(
            "CartPole-v1",
            num_envs=2,
            autoreset_mode=AutoresetMode.NEXT_STEP,
            wrappers=(lambda env: wrappers.DelayObservation(env, delay=2),),
            episode_lengths=episode_lengths,
        )

        try:
            vec_obs, vec_info = vec_env.reset(seed=123)
            per_obs, per_info = per_env.reset(seed=123)
            assert data_equivalence(vec_obs, per_obs)
            assert data_equivalence(vec_info, per_info)

            vec_env.action_space.seed(123)
            # Step until sub-env 0 ends (so pending autoreset flag is True for env 0)
            for _ in range(episode_lengths[0]):
                action = vec_env.action_space.sample()
                vec_ret = vec_env.step(action)
                per_ret = per_env.step(action)
                assert data_equivalence(vec_ret, per_ret)

            assert vec_env._autoreset_envs[0]
            assert not vec_env._autoreset_envs[1]

            reset_options = (
                {"reset_mask": np.array([True, False], dtype=np.bool_)}
                if partial_reset
                else None
            )
            vec_obs, vec_info = vec_env.reset(seed=456, options=reset_options)
            per_obs, per_info = per_env.reset(seed=456, options=reset_options)
            assert data_equivalence(vec_obs, per_obs)
            assert data_equivalence(vec_info, per_info)

            # Subsequent steps must not erroneously clear env 0's queue again
            for _ in range(5):
                action = vec_env.action_space.sample()
                assert data_equivalence(vec_env.step(action), per_env.step(action))
        finally:
            vec_env.close()
            per_env.close()


def test_same_step_composite_dict_space():
    """Tests SAME_STEP autoreset delaying of composite Dict observations in info['final_obs']."""

    def make_dict_env():
        return GenericTestEnv(
            observation_space=spaces.Dict(
                {"a": spaces.Box(0.0, 1.0, shape=(2,)), "b": spaces.Discrete(5)}
            )
        )

    vec_env = wrappers.vector.DelayObservation(
        make_staggered_vector_env(
            make_dict_env,
            num_envs=2,
            autoreset_mode=AutoresetMode.SAME_STEP,
            episode_lengths=(3, 5),
        ),
        delay=2,
    )
    per_env = make_staggered_vector_env(
        make_dict_env,
        num_envs=2,
        autoreset_mode=AutoresetMode.SAME_STEP,
        wrappers=(lambda env: wrappers.DelayObservation(env, delay=2),),
        episode_lengths=(3, 5),
    )

    try:
        vec_obs, vec_info = vec_env.reset(seed=123)
        per_obs, per_info = per_env.reset(seed=123)
        assert data_equivalence(vec_obs, per_obs)
        assert data_equivalence(vec_info, per_info)

        vec_env.action_space.seed(123)
        seen_final_obs = False
        for _ in range(15):
            action = vec_env.action_space.sample()
            vec_ret = vec_env.step(action)
            per_ret = per_env.step(action)
            assert data_equivalence(vec_ret, per_ret)
            if "final_obs" in vec_ret[4]:
                seen_final_obs = True
        assert seen_final_obs
    finally:
        vec_env.close()
        per_env.close()


def test_delay_failures():
    """Tests invalid delay arguments and numpy integer support."""
    env = gym.make_vec("CartPole-v1", num_envs=2, vectorization_mode="sync")
    try:
        with pytest.raises(
            TypeError,
            match=re.escape(
                "The delay is expected to be an integer, actual type: <class 'float'>"
            ),
        ):
            wrappers.vector.DelayObservation(env, delay=1.0)

        with pytest.raises(
            TypeError,
            match=re.escape(
                "The delay is expected to be an integer, actual type: <class 'bool'>"
            ),
        ):
            wrappers.vector.DelayObservation(env, delay=True)

        with pytest.raises(
            ValueError,
            match=re.escape(
                "The delay needs to be greater than or equal to zero, actual value: -1"
            ),
        ):
            wrappers.vector.DelayObservation(env, delay=-1)

        wrapped = wrappers.vector.DelayObservation(env, delay=np.int64(2))
        assert wrapped.delay == 2
        assert type(wrapped.delay) is int
    finally:
        env.close()


def test_autoreset_mode_metadata():
    """Tests missing and invalid autoreset_mode metadata handling."""
    env = SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(2)])
    env.metadata = {}
    with pytest.warns(UserWarning, match="missing `autoreset_mode` metadata key"):
        wrapped = wrappers.vector.DelayObservation(env, delay=1)
    assert wrapped.autoreset_mode == AutoresetMode.NEXT_STEP
    wrapped.close()

    bad_env = SyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(2)])
    bad_env.metadata = {"autoreset_mode": "NextStep"}
    with pytest.raises(
        TypeError,
        match="Expected env.metadata\\['autoreset_mode'\\] to be an AutoresetMode",
    ):
        wrappers.vector.DelayObservation(bad_env, delay=1)
    bad_env.close()
