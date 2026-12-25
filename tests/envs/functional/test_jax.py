import pytest

import gymnasium as gym

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
import jax.random as jrng  # noqa: E402
import numpy as np  # noqa: E402

from gymnasium.envs.phys2d.cartpole import (  # noqa: E402
    CartPoleFunctional,
    CartPoleJaxEnv,
    CartPoleJaxVectorEnv,
)
from gymnasium.envs.phys2d.pendulum import (  # noqa: E402
    PendulumFunctional,
    PendulumJaxEnv,
    PendulumJaxVectorEnv,
)
from gymnasium.envs.tabular.blackjack import BlackJackJaxEnv  # noqa: E402
from gymnasium.vector import AutoresetMode, SyncVectorEnv  # noqa: E402


@pytest.mark.parametrize("env_class", [CartPoleFunctional, PendulumFunctional])
def test_normal(env_class):
    env = env_class()
    rng = jrng.PRNGKey(0)

    state = env.initial(rng)
    env.action_space.seed(0)

    for _ in range(10):
        obs = env.observation(state, rng)
        action = env.action_space.sample()
        next_state = env.transition(state, action, rng)
        reward = env.reward(state, action, next_state, rng)
        terminal = env.terminal(next_state, rng)

        assert next_state.shape == state.shape
        try:
            float(reward)
        except ValueError:
            pytest.fail("Reward is not castable to float")
        try:
            bool(terminal)
        except ValueError:
            pytest.fail("Terminal is not castable to bool")

        assert next_state.dtype == jnp.float32
        assert isinstance(obs, jax.Array)
        assert obs.dtype == jnp.float32

        state = next_state


@pytest.mark.parametrize("env_class", [CartPoleFunctional, PendulumFunctional])
def test_jit(env_class):
    env = env_class()
    rng = jrng.PRNGKey(0)

    env.transform(jax.jit)
    state = env.initial(rng)
    env.action_space.seed(0)

    for _ in range(10):
        obs = env.observation(state, rng)
        action = env.action_space.sample()
        next_state = env.transition(state, action, rng)
        reward = env.reward(state, action, next_state, rng)
        terminal = env.terminal(next_state, rng)

        assert next_state.shape == state.shape
        try:
            float(reward)
        except ValueError:
            pytest.fail("Reward is not castable to float")
        try:
            bool(terminal)
        except ValueError:
            pytest.fail("Terminal is not castable to bool")

        assert next_state.dtype == jnp.float32
        assert isinstance(obs, jax.Array)
        assert obs.dtype == jnp.float32

        state = next_state


@pytest.mark.parametrize("env_class", [CartPoleFunctional, PendulumFunctional])
def test_vmap(env_class):
    env = env_class()
    num_envs = 10
    rng = jrng.split(jrng.PRNGKey(0), num_envs)

    env.transform(jax.vmap)
    env.transform(jax.jit)
    state = env.initial(rng)
    env.action_space.seed(0)

    for _ in range(10):
        obs = env.observation(state, None)
        action = jnp.array([env.action_space.sample() for _ in range(num_envs)])
        # if isinstance(env.action_space, Discrete):
        #     action = action.reshape((num_envs, 1))
        next_state = env.transition(state, action, None)
        terminal = env.terminal(next_state, None)
        reward = env.reward(state, action, next_state, None)

        assert next_state.shape == state.shape
        assert next_state.dtype == jnp.float32
        assert reward.shape == (num_envs,)
        assert reward.dtype == jnp.float32
        assert terminal.shape == (num_envs,)
        assert terminal.dtype == np.bool_
        assert isinstance(obs, jax.Array)
        assert obs.dtype == jnp.float32

        state = next_state


@pytest.mark.parametrize("env_class", [CartPoleJaxVectorEnv, PendulumJaxVectorEnv])
def test_vectorized(env_class):
    env = env_class(num_envs=10)
    assert env.metadata["autoreset_mode"] == AutoresetMode.NEXT_STEP
    env.action_space.seed(0)

    obs, info = env.reset(seed=0)
    assert obs.shape == (10,) + env.single_observation_space.shape
    assert isinstance(obs, jax.Array)
    assert isinstance(info, dict)

    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs.shape == (10,) + env.single_observation_space.shape
        assert isinstance(obs, jax.Array)
        assert reward.shape == (10,)
        assert isinstance(reward, jax.Array)
        assert terminated.shape == (10,)
        assert isinstance(terminated, jax.Array)
        assert truncated.shape == (10,)
        assert isinstance(truncated, jax.Array)
        assert isinstance(info, dict)

        # These were removed in the new autoreset order
        assert "final_observation" not in info
        assert "final_info" not in info
        assert "_final_observation" not in info
        assert "_final_info" not in info


@pytest.mark.parametrize(
    "env_class, kwargs",
    [
        (CartPoleJaxEnv, {"sutton_barto_reward": True, "masspole": 0.2}),
        (PendulumJaxEnv, {"g": 0.0}),
        (BlackJackJaxEnv, {"natural": True, "sutton_and_barto": False}),
        (CartPoleJaxVectorEnv, {"num_envs": 2, "sutton_barto_reward": True}),
        (PendulumJaxVectorEnv, {"num_envs": 2, "g": 0.0}),
    ],
)
def test_env_kwargs(env_class, kwargs):
    """Checks that the environment kwargs are used to set the environment parameters."""
    env = env_class(**kwargs)

    params = env.func_env.get_default_params(
        **{key: value for key, value in kwargs.items() if key != "num_envs"}
    )
    for key, value in kwargs.items():
        if key != "num_envs":
            assert getattr(params, key) == value

    env.reset(seed=0)
    env.step(env.action_space.sample())


def test_cartpole_sutton_barto_reward_kwarg():
    env = CartPoleJaxEnv(sutton_barto_reward=True)
    env.reset(seed=0)
    _, reward, terminated, _, _ = env.step(1)
    assert not terminated and reward == 0.0


def test_next_step_autoreset_reward():
    """After a sub-environment's episode ends, the next step resets it and
    must return a reward of 0, as documented for AutoresetMode.NEXT_STEP."""
    env = CartPoleJaxVectorEnv(num_envs=1)
    env.reset(seed=0)

    terminated = False
    for _ in range(500):
        obs, reward, terminated, truncated, info = env.step(jnp.array([0]))
        if terminated[0]:
            break
    assert terminated[0], "expected the episode to terminate"

    obs, reward, terminated, truncated, info = env.step(jnp.array([1]))
    assert reward[0] == 0.0
    assert not terminated[0] and not truncated[0]


def test_reset_clears_pending_autoreset():
    """An explicit reset() must clear a pending autoreset so the following
    step is a real transition, not a discarded reset step."""
    env = CartPoleJaxVectorEnv(num_envs=1)
    env.reset(seed=0)

    for _ in range(500):
        obs, reward, terminated, truncated, info = env.step(jnp.array([0]))
        if terminated[0]:
            break
    assert terminated[0], "expected the episode to terminate"

    env.reset(seed=123)
    env.step(jnp.array([1]))
    assert env.steps[0] == 1


def _mirror_step(func_env, num_envs, rng, state, action, did_reset, reset_count):
    """Recompute the exact expected outputs of FunctionalJaxVectorEnv.step
    from the FuncEnv primitives and the env's internal rng stream."""
    trans_rng, rng = jrng.split(rng)
    trans_rng = jrng.split(trans_rng, num_envs)

    next_state = func_env.transition(state, action, trans_rng)
    reward = func_env.reward(state, action, next_state, trans_rng)
    if did_reset:
        _, rng = jrng.split(rng)
    obs_rng = jrng.split(rng, num_envs)
    return next_state, reward, obs_rng


def test_mixed_batch_autoreset_exact_transitions():
    """During a mixed-batch autoreset, active lanes must keep their exact
    forward transition, reward and observation, and reset lanes must
    restart with reward 0. Covers termination- and truncation-driven
    staggered autoresets."""
    num_envs = 4
    env = CartPoleJaxVectorEnv(num_envs=num_envs, max_episode_steps=40)
    env.reset(seed=0)

    was_term = np.zeros(num_envs, dtype=bool)
    was_trunc = np.zeros(num_envs, dtype=bool)
    checked_termination_reset = False
    checked_truncation_reset = False

    for _ in range(200):
        # lane 0 balances, the rest push left: staggered terminations and a
        # staggered truncation when lane 0 reaches the time limit
        theta = np.asarray(env.state)[:, 2]
        action = np.zeros(num_envs, dtype=np.int64)
        action[0] = 1 if theta[0] > 0 else 0

        prev_done = was_term | was_trunc
        reset_lanes = np.where(prev_done)[0]
        mixed_reset = 0 < len(reset_lanes) < num_envs
        prev_state, prev_rng = env.state, env.rng

        obs, reward, terminated, truncated, info = env.step(jnp.array(action))

        if mixed_reset:
            active = ~prev_done
            exp_next, exp_reward, exp_obs_rng = _mirror_step(
                env.func_env,
                num_envs,
                prev_rng,
                prev_state,
                jnp.array(action),
                did_reset=True,
                reset_count=len(reset_lanes),
            )
            # active lanes: exact forward transition, reward and observation
            np.testing.assert_array_equal(
                np.asarray(env.state)[active], np.asarray(exp_next)[active]
            )
            np.testing.assert_array_equal(
                np.asarray(reward)[active], np.asarray(exp_reward)[active]
            )
            exp_obs = env.func_env.observation(env.state, exp_obs_rng)
            np.testing.assert_array_equal(np.asarray(obs), np.asarray(exp_obs))
            # reset lanes: fresh start, no reward, no done flags
            assert np.all(np.asarray(reward)[prev_done] == 0.0)
            assert not np.any(np.asarray(terminated)[prev_done])
            assert not np.any(np.asarray(truncated)[prev_done])
            assert np.all(np.asarray(env.steps)[prev_done] == 0)
            checked_termination_reset |= bool(np.any(was_term[prev_done]))
            checked_truncation_reset |= bool(np.any(was_trunc[prev_done]))

        was_term = np.asarray(terminated)
        was_trunc = np.asarray(truncated)
        if checked_termination_reset and checked_truncation_reset:
            break

    assert checked_termination_reset, "no staggered termination autoreset checked"
    assert checked_truncation_reset, "no staggered truncation autoreset checked"


def test_cartpole_matches_numpy_cartpole():
    """Checks that the jax CartPole has the same dynamics as the numpy CartPole."""
    from gymnasium.envs.classic_control.cartpole import CartPoleEnv

    func_env = CartPoleFunctional()
    numpy_env = CartPoleEnv()
    numpy_env.reset(seed=0)

    state = jnp.array([0.01, -0.02, 0.03, 0.01], dtype=jnp.float32)
    numpy_env.state = np.array(state, dtype=np.float64)
    for action in [1, 0, 1, 1, 0]:
        state = func_env.transition(state, action)
        numpy_obs, *_ = numpy_env.step(action)

        assert np.allclose(state, numpy_obs, atol=1e-5)


def test_cartpole_derived_params():
    params = CartPoleFunctional().get_default_params(masspole=0.2, length=1.0)
    assert np.isclose(params.total_mass, 1.2)
    assert np.isclose(params.polemass_length, 0.2)


@pytest.mark.parametrize("env_id", ["phys2d/CartPole-v2", "phys2d/Pendulum-v1"])
def test_vector_env_step_actions_keyword(env_id):
    """Tests that `step` accepts the `actions` keyword, as `VectorEnv.step` does."""
    envs = gym.make_vec(env_id, num_envs=2)
    envs.reset(seed=123)

    obs, *_ = envs.step(actions=envs.action_space.sample())
    assert obs.shape == envs.observation_space.shape

    envs.close()


def test_cartpole_vector_default_time_limit():
    """Tests that the jax and numpy vector CartPole have the same default time limit."""
    from gymnasium.envs.classic_control.cartpole import CartPoleVectorEnv

    assert (
        CartPoleJaxVectorEnv(num_envs=1).time_limit
        == CartPoleVectorEnv(num_envs=1).max_episode_steps
    )


def _set_numpy_vector_state(envs, state):
    """Sets the state of the numpy vector environment to a jax `(num_envs, state_dim)` state."""
    state = np.array(state, dtype=np.float64)
    if isinstance(envs, SyncVectorEnv):
        for sub_env, sub_state in zip(envs.envs, state, strict=True):
            sub_env.unwrapped.state = sub_state
    else:
        envs.unwrapped.state = state.T


@pytest.mark.parametrize(
    "jax_env_id, numpy_env_id, kwargs, reset_high, terminates",
    [
        ("phys2d/CartPole-v2", "CartPole-v1", {}, [0.05] * 4, True),
        (
            "phys2d/CartPole-v2",
            "CartPole-v1",
            {"sutton_barto_reward": True},
            [0.05] * 4,
            True,
        ),
        ("phys2d/Pendulum-v1", "Pendulum-v1", {}, [1.0] * 3, False),
        ("phys2d/Pendulum-v1", "Pendulum-v1", {"g": 5.0}, [1.0] * 3, False),
    ],
)
def test_vector_env_matches_numpy(
    jax_env_id, numpy_env_id, kwargs, reset_high, terminates
):
    """Tests that the jax and numpy vector environments are equivalent, including when autoresetting.

    The random number generators differ, so after comparing each step, the numpy environments
    are given the jax state. This also prevents float32 and float64 rounding from accumulating.
    """
    num_envs = 8
    # short enough for some CartPole sub-environments to be truncated and others terminated
    kwargs = {"num_envs": num_envs, "max_episode_steps": 25, **kwargs}
    jax_envs = gym.make_vec(jax_env_id, **kwargs)
    numpy_envs = gym.make_vec(numpy_env_id, **kwargs)
    assert jax_envs.metadata["autoreset_mode"] == numpy_envs.metadata["autoreset_mode"]
    assert jax_envs.action_space == numpy_envs.action_space
    assert jax_envs.observation_space == numpy_envs.observation_space

    jax_envs.reset(seed=123)
    numpy_envs.reset(seed=123)
    _set_numpy_vector_state(numpy_envs, jax_envs.unwrapped.state)
    numpy_envs.action_space.seed(123)

    prev_done = np.zeros(num_envs, dtype=np.bool_)
    seen = {"terminated": 0, "truncated": 0, "mixed_autoreset": 0, "explicit_reset": 0}
    for _ in range(300):
        actions = numpy_envs.action_space.sample()
        jax_obs, jax_reward, jax_term, jax_trunc, jax_info = jax_envs.step(actions)
        obs, reward, term, trunc, info = numpy_envs.step(actions)

        # the reset observations are random, so only their bounds can be compared
        np.testing.assert_allclose(
            np.asarray(jax_obs)[~prev_done], obs[~prev_done], atol=1e-4
        )
        assert np.all(np.abs(np.asarray(jax_obs)[prev_done]) <= reset_high)
        assert np.all(np.abs(obs[prev_done]) <= reset_high)

        np.testing.assert_allclose(jax_reward, reward, atol=1e-4)
        np.testing.assert_array_equal(jax_term, term)
        np.testing.assert_array_equal(jax_trunc, trunc)
        assert jax_info == info

        seen["terminated"] += term.sum()
        seen["truncated"] += trunc.sum()
        seen["mixed_autoreset"] += 0 < prev_done.sum() < num_envs
        prev_done = term | trunc

        # an explicit reset must clear the pending autoresets
        if prev_done.any() and seen["truncated"] and not seen["explicit_reset"]:
            jax_envs.reset()
            numpy_envs.reset()
            prev_done = np.zeros(num_envs, dtype=np.bool_)
            seen["explicit_reset"] += 1

        _set_numpy_vector_state(numpy_envs, jax_envs.unwrapped.state)

    assert seen["truncated"] and seen["explicit_reset"]
    if terminates:
        assert seen["terminated"] and seen["mixed_autoreset"]

    jax_envs.close()
    numpy_envs.close()


def test_cartpole_sutton_barto_reward_matches_numpy_cartpole():
    """Tests that the terminating step has a reward of -1 and all others 0, like the numpy CartPole."""
    from gymnasium.envs.classic_control.cartpole import CartPoleEnv

    func_env = CartPoleFunctional()
    params = func_env.get_default_params(sutton_barto_reward=True)
    numpy_env = CartPoleEnv(sutton_barto_reward=True)
    numpy_env.reset(seed=0)

    state = jnp.array(numpy_env.state, dtype=jnp.float32)
    rewards = []
    terminated = False
    while not terminated:
        next_state = func_env.transition(state, 1, None, params)
        reward = func_env.reward(state, 1, next_state, None, params)
        _, numpy_reward, terminated, *_ = numpy_env.step(1)

        assert func_env.terminal(next_state, None, params) == terminated
        assert reward == numpy_reward
        rewards.append(float(reward))
        state = next_state

    assert len(rewards) > 1
    assert rewards == [0.0] * (len(rewards) - 1) + [-1.0]


@pytest.mark.parametrize("env_class", [CartPoleJaxVectorEnv, PendulumJaxVectorEnv])
@pytest.mark.parametrize("num_envs", [1, 3])
def test_vector_env_render(env_class, num_envs):
    """Tests that `render` returns an image of each sub-environment."""
    pytest.importorskip("pygame")

    envs = env_class(num_envs=num_envs, render_mode="rgb_array")
    envs.reset(seed=123)
    envs.action_space.seed(123)
    for _ in range(5):
        envs.step(envs.action_space.sample())

    images = envs.render()
    assert isinstance(images, tuple)
    assert len(images) == num_envs
    for i, image in enumerate(images):
        # each image must be of its own sub-environment
        _, expected = envs.func_env.render_image(
            envs.state[i], envs._get_render_state(i)
        )
        assert image.dtype == np.uint8
        np.testing.assert_array_equal(image, expected)
        assert all(not np.array_equal(image, other) for other in images[:i])

    envs.close()


@pytest.mark.parametrize(
    "jax_env_id, numpy_env_id",
    [("phys2d/CartPole-v2", "CartPole-v1"), ("phys2d/Pendulum-v1", "Pendulum-v1")],
)
def test_vector_env_render_matches_numpy(jax_env_id, numpy_env_id):
    """Tests that the jax and numpy vector environments render the same images."""
    pytest.importorskip("pygame")

    kwargs = {"num_envs": 3, "render_mode": "rgb_array", "max_episode_steps": 5}
    jax_envs = gym.make_vec(jax_env_id, **kwargs)
    numpy_envs = gym.make_vec(numpy_env_id, **kwargs)
    jax_envs.reset(seed=123)
    numpy_envs.reset(seed=123)
    numpy_envs.action_space.seed(123)

    # includes the images after `reset` and of the autoreset on the sixth step
    for step in range(8):
        if step > 0:
            actions = numpy_envs.action_space.sample()
            jax_envs.step(actions)
            numpy_envs.step(actions)
        _set_numpy_vector_state(numpy_envs, jax_envs.unwrapped.state)

        for jax_image, image in zip(
            jax_envs.render(), numpy_envs.render(), strict=True
        ):
            assert jax_image.shape == image.shape
            # float32 and float64 states can round to different pixels on the edges of shapes
            assert np.mean(np.any(jax_image != image, axis=-1)) < 1e-4

    jax_envs.close()
    numpy_envs.close()


def test_pendulum_render_matches_numpy():
    """Tests that the single jax and numpy Pendulum render the same images, including the torque arrow."""
    pytest.importorskip("pygame")

    jax_env = gym.make("phys2d/Pendulum-v1", render_mode="rgb_array")
    numpy_env = gym.make("Pendulum-v1", render_mode="rgb_array")
    jax_env.reset(seed=123)
    numpy_env.reset(seed=123)

    # `None` resets the environments, which removes the arrow
    for action in [1.5, -0.5, 5.0, None, 1.0]:
        if action is None:
            jax_env.reset()
            numpy_env.reset()
        else:
            jax_env.step(np.array([action], dtype=np.float32))
            numpy_env.step(np.array([action], dtype=np.float32))
        numpy_env.unwrapped.state = np.array(jax_env.unwrapped.state, dtype=np.float64)

        jax_image, image = jax_env.render(), numpy_env.render()
        assert np.mean(np.any(jax_image != image, axis=-1)) < 1e-4

    jax_env.close()
    numpy_env.close()


@pytest.mark.parametrize(
    "env_class, kwargs, index, high",
    [
        (CartPoleJaxEnv, {"x_threshold": 5.0}, 0, 10.0),
        (CartPoleJaxVectorEnv, {"num_envs": 2, "x_threshold": 5.0}, 0, 10.0),
        (PendulumJaxEnv, {"max_speed": 20.0}, 2, 20.0),
        (PendulumJaxVectorEnv, {"num_envs": 2, "max_speed": 20.0}, 2, 20.0),
    ],
)
def test_env_kwargs_observation_space(env_class, kwargs, index, high):
    """Tests that the observation space's bounds use the environment parameters."""
    env = env_class(**kwargs)
    assert np.all(env.observation_space.high[..., index] == high)
    assert np.all(env.observation_space.low[..., index] == -high)


@pytest.mark.parametrize("env_class", [PendulumJaxEnv, CartPoleJaxEnv])
def test_env_kwargs_render(env_class):
    """Tests that rendering uses the environment parameters."""
    pytest.importorskip("pygame")

    if env_class is PendulumJaxEnv:
        kwargs, shape = {"screen_dim": 300}, (300, 300, 3)
    else:
        kwargs, shape = {"screen_width": 300, "screen_height": 200}, (200, 300, 3)

    env = env_class(render_mode="rgb_array", **kwargs)
    env.reset(seed=0)
    assert env.render().shape == shape
    env.close()
