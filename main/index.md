![Lunar Lander](_static/videos/box2d/lunar_lander.gif)

**Gymnasium is a maintained fork of OpenAI’s Gym library.** If you are moving an existing project from Gym, see the [migration guide](introduction/migration_guide.md).

The example below runs Lunar Lander with random actions. Install its dependencies with `pip install "gymnasium[box2d]"`.

```python
import gymnasium as gym

# Initialise the environment
env = gym.make("LunarLander-v3", render_mode="human")

# Reset the environment to generate the first observation
observation, info = env.reset(seed=42)
for _ in range(1000):
    # this is where you would insert your policy
    action = env.action_space.sample()

    # step (transition) through the environment with the action
    # receiving the next observation, reward and if the episode has terminated or truncated
    observation, reward, terminated, truncated, info = env.step(action)

    # If the episode has ended then we can reset to start a new episode
    if terminated or truncated:
        observation, info = env.reset()

env.close()
```
