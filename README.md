[![Python](https://img.shields.io/pypi/pyversions/gymnasium.svg)](https://pypi.org/project/gymnasium/)
[![PyPI version](https://img.shields.io/pypi/v/gymnasium.svg)](https://pypi.org/project/gymnasium/)
[![Tests](https://img.shields.io/github/actions/workflow/status/Farama-Foundation/Gymnasium/run-pytest.yml?branch=main&label=tests)](https://github.com/Farama-Foundation/Gymnasium/actions/workflows/run-pytest.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

<p align="center">
  <a href="https://gymnasium.farama.org/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/main/docs/_static/img/gymnasium-text-transparent-white.png">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/main/docs/_static/img/gymnasium-text-transparent.png">
      <img alt="Gymnasium" src="https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/main/docs/_static/img/gymnasium-text-transparent.png" width="500px">
    </picture>
  </a>
</p>

Gymnasium provides a standard Python API for reinforcement learning environments. You can use the same training loop to compare agents across tasks, from balancing a pole to controlling a simulated robot. Gymnasium is the maintained fork of OpenAI’s [Gym](https://github.com/openai/gym).

[Documentation](https://gymnasium.farama.org/) · [PyPI](https://pypi.org/project/gymnasium/) · [arXiv](https://arxiv.org/abs/2407.17032) · [License](https://github.com/Farama-Foundation/Gymnasium/blob/main/LICENSE) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/Farama-Foundation/Gymnasium/issues) · [Farama Discord](https://discord.gg/PfR7a79FpQ)

## Environments

Gymnasium includes the following families of environments along with a wide variety of third-party environments
* [Classic Control](https://gymnasium.farama.org/environments/classic_control/) - These are classic reinforcement learning tasks based on real-world problems and physics.
* [Box2D](https://gymnasium.farama.org/environments/box2d/) - These games use Box2D for physics and Pygame for rendering.
* [Toy Text](https://gymnasium.farama.org/environments/toy_text/) - These environments are designed to be extremely simple, with small discrete state and action spaces, and hence easy to learn. As a result, they are suitable for debugging implementations of reinforcement learning algorithms.
* [MuJoCo](https://gymnasium.farama.org/environments/mujoco/) - These environments use the MuJoCo physics engine to simulate multi-joint control tasks.
* [Atari](https://ale.farama.org/) - The Arcade Learning Environment provides Atari 2600 games of varying difficulty.
* [Third-party](https://gymnasium.farama.org/environments/third_party_environments/) - A number of environments have been created that are compatible with the Gymnasium API.
  For environments using the OpenAI Gym v0.21 API, run `pip install "shimmy[gym-v21]"`, import `gymnasium`, and use `gymnasium.make("shimmy:GymV21Environment-v0", env_id="CartPole-v1")`.
  For the OpenAI Gym v0.26 API, run `pip install "shimmy[gym-v26]"`, import `gymnasium`, and use `gymnasium.make("shimmy:GymV26Environment-v0", env_id="CartPole-v1")`.
  Replace `CartPole-v1` with the ID of your Gym environment.

## Installation

To install the base Gymnasium library, use `pip install gymnasium`

This does not include dependencies for all families of environments (there's a massive number, and some can be problematic to install on certain systems). You can install these dependencies for one family like `pip install "gymnasium[atari]"` or use `pip install "gymnasium[all]"` to install all dependencies.

## API

The Gymnasium API models environments as simple Python `env` classes. Creating environment instances and interacting with them is simple. Here's an example using the "CartPole-v1" environment:

```python
import gymnasium as gym
env = gym.make("CartPole-v1")

observation, info = env.reset(seed=42)
for _ in range(1000):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        observation, info = env.reset()
env.close()
```

## Notable Related Libraries

Please note that this is an incomplete list, and just includes libraries that the maintainers most commonly point newcomers to when asked for recommendations.

* [CleanRL](https://github.com/vwxyzjn/cleanrl) is a learning library based on the Gymnasium API. It is designed to cater to newer people in the field and provides very good reference implementations.
* [PettingZoo](https://github.com/Farama-Foundation/PettingZoo) is a multi-agent version of Gymnasium with a number of implemented environments, for example, multi-agent Atari environments.
* The Farama Foundation also has a collection of many other [environments](https://farama.org/projects) that are maintained by the same team as Gymnasium and use the Gymnasium API.

## Environment Versioning

Gymnasium keeps strict versioning for reproducibility reasons. All environments end in a suffix like "-v0".  When changes are made to environments that might impact learning results, the number is increased by one to prevent potential confusion. These were inherited from Gym.

## Contributing

We welcome contributions from the community!
Please see our [CONTRIBUTING.md](https://github.com/Farama-Foundation/Gymnasium/blob/main/CONTRIBUTING.md) for details on how to get started.

## Support Gymnasium's Development

If you are financially able to do so and would like to support the development of Gymnasium, please join others in the community in [donating to us](https://github.com/sponsors/Farama-Foundation).

## Citation

You can cite Gymnasium using our [related paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d7ff1795e8527f6443371c3933bdb52b-Abstract-Datasets_and_Benchmarks_Track.html) as:

```
@inproceedings{NEURIPS2025_d7ff1795,
 author = {Towers, Mark and Kwiatkowski, Ariel and Balis, John and De Cola, Gianluca and Deleu, Tristan and Goul\~{a}o, Manuel and Andreas, Kallinteris and Krimmel, Markus and KG, Arjun and Perez-Vicente, Rodrigo and Terry, J and Pierr\'{e}, Andrea and Schulhoff, Sander and Tai, Jun Jet and Tan, Hannah and Younis, Omar G.},
 booktitle = {Advances in Neural Information Processing Systems},
 doi = {10.52202/085713-4916},
 editor = {D. Belgrave and C. Zhang and H. Lin and R. Pascanu and P. Koniusz and M. Ghassemi and N. Chen},
 pages = {},
 publisher = {Curran Associates, Inc.},
 title = {Gymnasium: A Standard Interface for Reinforcement Learning Environments},
 url = {https://proceedings.neurips.cc/paper_files/paper/2025/file/d7ff1795e8527f6443371c3933bdb52b-Paper-Datasets_and_Benchmarks_Track.pdf},
 volume = {38, Main Conference},
 year = {2025}
}
```
