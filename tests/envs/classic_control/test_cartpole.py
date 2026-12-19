import numpy as np
import pytest

import gymnasium as gym


def _expected_next_state(
    state: np.ndarray,
    action: int,
    *,
    gravity: float,
    masscart: float,
    masspole: float,
    length: float,
    force_mag: float,
    tau: float,
) -> np.ndarray:
    x, x_dot, theta, theta_dot = (float(v) for v in state)
    total_mass = masspole + masscart
    polemass_length = masspole * length
    force = force_mag if action == 1 else -force_mag
    costheta = np.cos(theta)
    sintheta = np.sin(theta)

    temp = (force + polemass_length * np.square(theta_dot) * sintheta) / total_mass
    thetaacc = (gravity * sintheta - costheta * temp) / (
        length * (4.0 / 3.0 - masspole * np.square(costheta) / total_mass)
    )
    xacc = temp - polemass_length * thetaacc * costheta / total_mass

    return np.array(
        [
            x + tau * x_dot,
            x_dot + tau * xacc,
            theta + tau * theta_dot,
            theta_dot + tau * thetaacc,
        ],
        dtype=np.float32,
    )


@pytest.mark.parametrize("attr", ["masscart", "masspole", "length"])
def test_cartpole_parameter_mutation_updates_derived_dynamics(attr: str):
    env = gym.make("CartPole-v1")
    env.reset(seed=0)
    unwrapped = env.unwrapped

    setattr(unwrapped, attr, getattr(unwrapped, attr) * 2.0)
    assert np.isclose(unwrapped.total_mass, unwrapped.masspole + unwrapped.masscart)
    assert np.isclose(unwrapped.polemass_length, unwrapped.masspole * unwrapped.length)

    initial_state = np.array([0.0, 0.5, 0.1, -0.3], dtype=np.float32)
    unwrapped.state = initial_state.copy()
    obs, _, _, _, _ = env.step(1)

    expected = _expected_next_state(
        initial_state,
        1,
        gravity=unwrapped.gravity,
        masscart=unwrapped.masscart,
        masspole=unwrapped.masspole,
        length=unwrapped.length,
        force_mag=unwrapped.force_mag,
        tau=unwrapped.tau,
    )
    np.testing.assert_allclose(obs, expected, rtol=1e-6, atol=1e-6)
    env.close()


@pytest.mark.parametrize("attr", ["masscart", "masspole", "length"])
def test_cartpole_vector_parameter_mutation_updates_derived_dynamics(attr: str):
    envs = gym.make_vec(
        "CartPole-v1", num_envs=2, vectorization_mode="vector_entry_point"
    )
    envs.reset(seed=0)
    unwrapped = envs.unwrapped

    setattr(unwrapped, attr, getattr(unwrapped, attr) * 2.0)
    assert np.isclose(unwrapped.total_mass, unwrapped.masspole + unwrapped.masscart)
    assert np.isclose(unwrapped.polemass_length, unwrapped.masspole * unwrapped.length)

    initial_state = np.array(
        [[0.0, 0.0], [0.5, -0.2], [0.1, -0.1], [-0.3, 0.2]], dtype=np.float32
    )
    unwrapped.state = initial_state.copy()
    obs, _, _, _, _ = envs.step(np.array([1, 0]))

    for idx, action in enumerate((1, 0)):
        expected = _expected_next_state(
            initial_state[:, idx],
            action,
            gravity=unwrapped.gravity,
            masscart=unwrapped.masscart,
            masspole=unwrapped.masspole,
            length=unwrapped.length,
            force_mag=unwrapped.force_mag,
            tau=unwrapped.tau,
        )
        np.testing.assert_allclose(obs[idx], expected, rtol=1e-6, atol=1e-6)
    envs.close()
