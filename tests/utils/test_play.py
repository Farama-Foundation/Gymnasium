import os
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from itertools import product

import numpy as np
import pygame
import pytest
from pygame import KEYDOWN, KEYUP, QUIT, event
from pygame.event import Event

import gymnasium as gym
from gymnasium.utils.play import MissingKeysToAction, PlayableGame, play
from tests.testing_env import GenericTestEnv

RELEVANT_KEY_1 = ord("a")  # 97
RELEVANT_KEY_2 = ord("d")  # 100
IRRELEVANT_KEY = 1


PlayableEnv = partial(
    GenericTestEnv,
    metadata={"render_modes": ["rgb_array"]},
    render_func=lambda self: np.ones((10, 10, 3)),
)


class KeysToActionWrapper(gym.Wrapper):
    def __init__(self, env, keys_to_action):
        super().__init__(env)
        self.keys_to_action = keys_to_action

    def get_keys_to_action(self):
        return self.keys_to_action


class PlayStatus:
    def __init__(self, callback: Callable):
        self.data_callback = callback
        self.cumulative_reward = 0
        self.last_observation = None

    def callback(self, obs_t, obs_tp1, action, rew, terminated, truncated, info):
        _, obs_tp1, _, rew, _, _, _ = self.data_callback(
            obs_t, obs_tp1, action, rew, terminated, truncated, info
        )
        self.cumulative_reward += rew
        self.last_observation = obs_tp1


def dummy_keys_to_action() -> dict[tuple[int], int]:
    return {(RELEVANT_KEY_1,): 0, (RELEVANT_KEY_2,): 1}


def dummy_keys_to_action_int() -> dict[int, int]:
    return {RELEVANT_KEY_1: 0, RELEVANT_KEY_2: 1}


def dummy_keys_to_action_str() -> dict[str, int]:
    """{'a': 0, 'd': 1}"""
    return {chr(RELEVANT_KEY_1): 0, chr(RELEVANT_KEY_2): 1}


@pytest.fixture(autouse=True)
def close_pygame():
    yield
    pygame.quit()


def test_play_relevant_keys():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())
    assert game.relevant_keys == {RELEVANT_KEY_1, RELEVANT_KEY_2}


def test_play_relevant_keys_no_mapping():
    env = PlayableEnv(render_mode="rgb_array")

    with pytest.raises(MissingKeysToAction):
        PlayableGame(env)


def test_play_relevant_keys_with_env_attribute():
    """Env has a keys_to_action attribute"""
    env = PlayableEnv(render_mode="rgb_array")
    env.get_keys_to_action = dummy_keys_to_action
    game = PlayableGame(env)
    assert game.relevant_keys == {RELEVANT_KEY_1, RELEVANT_KEY_2}


def test_video_size_no_zoom():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())
    assert game.video_size == env.render().shape[:2]


def test_video_size_zoom():
    env = PlayableEnv(render_mode="rgb_array")
    zoom = 2.2
    game = PlayableGame(env, dummy_keys_to_action(), zoom)
    assert game.video_size == tuple(int(dim * zoom) for dim in env.render().shape[:2])


def test_keyboard_quit_event():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())
    event = Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE})
    assert game.running is True
    game.process_event(event)
    assert game.running is False


def test_pygame_quit_event():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())
    event = Event(pygame.QUIT)
    assert game.running is True
    game.process_event(event)
    assert game.running is False


def test_keyboard_relevant_keydown_event():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())
    event = Event(pygame.KEYDOWN, {"key": RELEVANT_KEY_1})
    game.process_event(event)
    assert game.pressed_keys == {RELEVANT_KEY_1}


def test_keyboard_irrelevant_keydown_event():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())
    event = Event(pygame.KEYDOWN, {"key": IRRELEVANT_KEY})
    game.process_event(event)
    assert game.pressed_keys == set()


def test_keyboard_keyup_event():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())
    event = Event(pygame.KEYDOWN, {"key": RELEVANT_KEY_1})
    game.process_event(event)
    event = Event(pygame.KEYUP, {"key": RELEVANT_KEY_1})
    game.process_event(event)
    assert game.pressed_keys == set()


def test_play_loop_real_env():
    SEED = 42
    ENV = "CartPole-v1"

    # If apply_wrapper is true, we provide keys_to_action through the environment. If str_keys is true, the
    # keys_to_action dictionary will have strings as keys
    for apply_wrapper, key_type in product([False, True], ["str", "int", "tuple"]):
        # set of key events to inject into the play loop as callback
        callback_events = [
            Event(KEYDOWN, {"key": RELEVANT_KEY_1}),
            Event(KEYUP, {"key": RELEVANT_KEY_1}),
            Event(KEYDOWN, {"key": RELEVANT_KEY_2}),
            Event(KEYUP, {"key": RELEVANT_KEY_2}),
            Event(KEYDOWN, {"key": RELEVANT_KEY_1}),
            Event(KEYUP, {"key": RELEVANT_KEY_1}),
            Event(KEYDOWN, {"key": RELEVANT_KEY_1}),
            Event(KEYUP, {"key": RELEVANT_KEY_1}),
            Event(KEYDOWN, {"key": RELEVANT_KEY_2}),
            Event(KEYUP, {"key": RELEVANT_KEY_2}),
            Event(QUIT),
        ]
        keydown_events = [k for k in callback_events if k.type == KEYDOWN]

        def callback(
            obs_t,
            obs_tp1,
            action,
            rew,
            terminated,
            truncated,
            info,
            callback_events=callback_events,
        ):
            pygame_event = callback_events.pop(0)
            event.post(pygame_event)

            # after releasing a key, post new events until
            # we have one keydown
            while pygame_event.type == KEYUP:
                pygame_event = callback_events.pop(0)
                event.post(pygame_event)

            return obs_t, obs_tp1, action, rew, terminated, truncated, info

        env = gym.make(ENV, render_mode="rgb_array", disable_env_checker=True)
        env.reset(seed=SEED)

        if key_type == "tuple":
            keys_to_action = dummy_keys_to_action()
        elif key_type == "str":
            keys_to_action = dummy_keys_to_action_str()
        elif key_type == "int":
            keys_to_action = dummy_keys_to_action_int()
        else:
            raise AssertionError

        # first action is 0 because at the first iteration
        # we can not inject a callback event into play()
        obs, _, _, _, _ = env.step(0)
        for e in keydown_events:
            if key_type == "tuple":
                action = keys_to_action[(e.key,)]
            elif key_type == "str":
                action = keys_to_action[chr(e.key)]
            elif key_type == "int":
                action = keys_to_action[e.key]
            else:
                raise AssertionError
            obs, _, _, _, _ = env.step(action)

        env_play = gym.make(ENV, render_mode="rgb_array", disable_env_checker=True)
        if apply_wrapper:
            env_play = KeysToActionWrapper(env, keys_to_action=keys_to_action)
            assert hasattr(env_play, "get_keys_to_action")

        status = PlayStatus(callback)
        play(
            env_play,
            callback=status.callback,
            keys_to_action=None if apply_wrapper else keys_to_action,
            seed=SEED,
        )

        assert (status.last_observation == obs).all()


def test_play_no_keys():
    with pytest.raises(MissingKeysToAction):
        play(gym.make("CartPole-v1", render_mode="rgb_array"))


def test_wrong_render_mode():
    with pytest.raises(
        ValueError,
        match=r"PlayableGame wrapper works only with rgb_array and rgb_array_list render modes",
    ):
        play(gym.make("CartPole-v1"), keys_to_action={})


def test_pygame_window_resize():
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())

    assert game.original_video_size == (10, 10)

    event = Event(pygame.WINDOWRESIZED, {"x": 25, "y": 30})
    game.process_event(event)

    assert isinstance(game.video_size[0], int)
    assert isinstance(game.video_size[1], int)

    assert game.video_size == (25, 25)

    for _ in range(10):
        game.process_event(Event(pygame.WINDOWRESIZED, {"x": 50, "y": 50}))
        game.process_event(Event(pygame.WINDOWRESIZED, {"x": 15, "y": 15}))

    assert game.video_size == (15, 15)


def test_keyboard_keyup_unpressed_key_no_crash():
    """Simulates a window focus mismatch or OS key-bounce where a KEYUP event is received without a preceding KEYDOWN."""
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())

    assert len(game.pressed_keys) == 0

    event = Event(pygame.KEYUP, {"key": RELEVANT_KEY_1})
    game.process_event(event)

    assert len(game.pressed_keys) == 0


def test_keyboard_duplicate_keydown_event():
    """Simulates keyboard auto-repeat (holding down a key) which dispatches multiple KEYDOWN events but only one KEYUP."""
    env = PlayableEnv(render_mode="rgb_array")
    game = PlayableGame(env, dummy_keys_to_action())

    event_down = Event(pygame.KEYDOWN, {"key": RELEVANT_KEY_1})
    game.process_event(event_down)
    game.process_event(event_down)

    event_up = Event(pygame.KEYUP, {"key": RELEVANT_KEY_1})
    game.process_event(event_up)

    assert len(game.pressed_keys) == 0


def test_invalid_zoom_validation():
    """Verify that passing an invalid zoom factor raises a ValueError at the API boundary."""
    env = PlayableEnv(render_mode="rgb_array")

    # Test negative zoom
    with pytest.raises(ValueError, match="Zoom must be a positive float"):
        PlayableGame(env, dummy_keys_to_action(), zoom=-1.5)

    # Test zero zoom
    with pytest.raises(ValueError, match="Zoom must be a positive float"):
        PlayableGame(env, dummy_keys_to_action(), zoom=0.0)


def test_play_callback_receives_reset_observation():
    """The first ``obs_t`` of an episode passed to the callback is the reset observation, not the ``(obs, info)`` tuple."""
    seed = 42
    expected_obs, _ = gym.make("CartPole-v1").reset(seed=seed)
    observations = []

    def callback(obs_t, obs_tp1, action, rew, terminated, truncated, info):
        observations.append(obs_t)
        event.post(Event(QUIT))

    play(
        gym.make("CartPole-v1", render_mode="rgb_array"),
        callback=callback,
        keys_to_action=dummy_keys_to_action(),
        seed=seed,
    )

    assert len(observations) == 1
    assert isinstance(observations[0], np.ndarray)
    assert np.all(observations[0] == expected_obs)


def test_play_wait_on_player_rgb_array_list(monkeypatch):
    """``wait_on_player`` keeps showing the current frame while ``rgb_array_list`` has no new frames."""
    flips = []
    real_flip = pygame.display.flip

    def flip_then_quit():
        # no key is pressed, so the player never steps: quit after a few idle frames
        real_flip()
        flips.append(1)
        if len(flips) == 5:
            pygame.event.post(pygame.event.Event(QUIT))

    monkeypatch.setattr(pygame.display, "flip", flip_then_quit)
    env = gym.make("CartPole-v1", render_mode="rgb_array_list")

    play(env, keys_to_action=dummy_keys_to_action(), wait_on_player=True)

    assert len(flips) >= 5


def test_play_wait_on_player_keeps_rendering_rgb_array(monkeypatch):
    """``wait_on_player`` still renders idle frames in ``rgb_array`` mode, so effects such as LunarLander's exhaust fade out."""
    flips = []
    real_flip = pygame.display.flip

    def flip_then_quit():
        real_flip()
        flips.append(1)
        if len(flips) == 5:
            pygame.event.post(pygame.event.Event(QUIT))

    monkeypatch.setattr(pygame.display, "flip", flip_then_quit)
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    renders = []
    real_render = env.render

    def counting_render():
        renders.append(1)
        return real_render()

    monkeypatch.setattr(env, "render", counting_render)

    play(env, keys_to_action=dummy_keys_to_action(), wait_on_player=True)

    # one render per loop iteration, not only after the reset
    assert len(renders) >= len(flips) >= 5


@pytest.mark.parametrize(
    "noop, expected_actions", [(None, [1, 0, 1, 2, 1, 1]), (2, [2, 0, 1, 2, 2, 2])]
)
def test_play_mountain_car_default_keys(noop, expected_actions):
    """MountainCar's own key mapping plays, and coasts for no key or an unknown combination unless ``noop`` is given."""
    events = [
        Event(KEYDOWN, {"key": pygame.K_LEFT}),
        Event(KEYDOWN, {"key": pygame.K_RIGHT}),
        Event(KEYUP, {"key": pygame.K_LEFT}),
        Event(KEYUP, {"key": pygame.K_RIGHT}),
        Event(KEYDOWN, {"key": pygame.K_UP}),
        Event(QUIT),
    ]
    actions = []

    def callback(obs_t, obs_tp1, action, rew, terminated, truncated, info):
        actions.append(action)
        event.post(events.pop(0))

    play(
        gym.make("MountainCar-v0", render_mode="rgb_array"),
        callback=callback,
        noop=noop,
    )

    assert actions == expected_actions


@pytest.mark.parametrize("setup_mode", ["env", "use", "pyplot", "rcfile"])
def test_play_preserves_matplotlib_backend(setup_mode, tmp_path):
    """Importing play must not replace a backend chosen by the evaluation script."""
    pytest.importorskip("matplotlib")
    code = """
import matplotlib
from gymnasium.utils.play import PlayPlot
import matplotlib.pyplot as plt

assert matplotlib.get_backend().lower() == "agg"
plotter = PlayPlot(lambda *args: [0.0], 2, ["Reward"])
plt.close(plotter.fig)
"""
    env = {**os.environ}
    if setup_mode == "env":
        env["MPLBACKEND"] = "Agg"
    elif setup_mode == "use":
        env.pop("MPLBACKEND", None)
        code = "import matplotlib; matplotlib.use('Agg')\n" + code
    elif setup_mode == "pyplot":
        env.pop("MPLBACKEND", None)
        code = (
            "import matplotlib; matplotlib.use('Agg'); "
            "import matplotlib.pyplot as plt; plt.figure()\n" + code
        )
    else:
        env.pop("MPLBACKEND", None)
        rcfile = tmp_path / "matplotlibrc"
        rcfile.write_text("backend: Agg\n")
        env["MATPLOTLIBRC"] = str(rcfile)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
