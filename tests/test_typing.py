"""Static type assertions, checked by ``ty`` rather than at runtime."""

from typing import TYPE_CHECKING, Any, assert_type

if TYPE_CHECKING:
    from gymnasium.envs.box2d.lunar_lander import LunarLander
    from gymnasium.envs.classic_control.pendulum import PendulumEnv
    from gymnasium.envs.mujoco.ant_v5 import AntEnv
    from gymnasium.envs.phys2d.cartpole import CartPoleJaxEnv
    from gymnasium.envs.tabular.cliffwalking import CliffWalkingJaxEnv
    from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv
    from gymnasium.wrappers import Autoreset

    def check_autoreset_observation(env: Autoreset[int, int]) -> None:
        observation, _ = env.reset()
        assert_type(observation, int)
        assert_type(env.step(0)[0], int)

    # Env subclasses keep the `metadata` type declared on `gymnasium.Env`
    assert_type(LunarLander.metadata, dict[str, Any])
    assert_type(PendulumEnv.metadata, dict[str, Any])
    assert_type(AntEnv.metadata, dict[str, Any])
    assert_type(CartPoleJaxEnv.metadata, dict[str, Any])
    assert_type(CliffWalkingJaxEnv.metadata, dict[str, Any])
    assert_type(FrozenLakeEnv.metadata, dict[str, Any])
