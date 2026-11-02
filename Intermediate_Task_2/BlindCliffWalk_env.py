from numbers import Integral

import gymnasium as gym
from gymnasium import spaces
import numpy as np


def _validate_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer (not a boolean).")
    return int(value)


class BlindCliffWalk_environment(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, n):
        super().__init__()
        n = _validate_integer(n, "n")
        if n < 2:
            raise ValueError("Number of states must be at least 2.")

        self.n = n
        self.state_space = np.arange(n)
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(n + 1)
        # self.reward_matrix = np.zeros((n, 2))
        # self.reward_matrix[n - 1, (n - 1) % 2] = 1
        self.state = None
        self._terminated = False

    def _validate_state(self, state):
        state = _validate_integer(state, "state")
        if not 0 <= state < self.n:
            raise ValueError(f"state must be in [0, {self.n - 1}].")
        return state

    def run_one_step(self, state, action):

        state = self._validate_state(state)
        action = _validate_integer(action, "action")
        if not self.action_space.contains(action):
            raise ValueError("action must be 0 or 1.")

        correct = state % 2
        if action != correct:
            return None, 0, True
        if state == self.n - 1:
            return None, 1, True
        # reward = self.reward_matrix[state, action]
        reward = 0                  #You dont need the reward matrix if this line is used, then reward for this step is 0
        return state + 1, reward, False

    def reset(self, *, seed=None, options=None):

        if seed is not None:
            seed = _validate_integer(seed, "seed")
            if seed < 0:
                raise ValueError("seed must be non-negative.")
        if options is not None:
            if not isinstance(options, dict):
                raise TypeError("options must be a dictionary or None.")
            if options:
                raise ValueError("This environment does not support reset options.")
            
        super().reset(seed=seed)
        self.state = 0
        self._terminated = False
        return self.state, {}

    def step(self, action):

        if self.state is None:
            raise gym.error.ResetNeeded("Call reset() before step().")
        if self._terminated:
            raise gym.error.ResetNeeded("Episode has ended; call reset() before step().")
        next_state, reward, terminated = self.run_one_step(self.state, action)
        self.state = self.n if terminated else next_state
        self._terminated = terminated
        return self.state, reward, terminated, False, {}


def random_policy(env, state):

    if not isinstance(env, BlindCliffWalk_environment):
        raise TypeError("env must be a BlindCliffWalk_environment.")
    env._validate_state(state)
    return int(env.action_space.sample())       # From action space, it will select a random action


def generate_episode(env, policy=random_policy):

    if not isinstance(env, BlindCliffWalk_environment):
        raise TypeError("env must be a BlindCliffWalk_environment.")
    if not callable(policy):
        raise TypeError("policy must be callable as policy(env, state).")
    state, _ = env.reset()
    done = False
    trajectory = []

    while not done:
        action = policy(env, state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        trajectory.append((state, action, reward, next_state, done))
        state = next_state

    return trajectory


if __name__ == '__main__':
    env = BlindCliffWalk_environment(n=5)
    num_episodes = 500
    for e in range(num_episodes):
        trajectory = generate_episode(env)
        print(f"Episode {e + 1}: {trajectory}")
    env.close()
