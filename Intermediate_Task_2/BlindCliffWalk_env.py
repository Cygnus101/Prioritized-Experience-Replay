from numbers import Integral

import gymnasium as gym
from gymnasium import spaces
import numpy as np


def _validate_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer (not a boolean).")
    return int(value)


class BlindCliffWalk_environment(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, n, render_mode=None, render_fps=4):
        super().__init__()
        n = _validate_integer(n, "n")
        if n < 2:
            raise ValueError("Number of states must be at least 2.")

        if render_mode is not None and render_mode not in ("human", "rgb_array"):
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'.")
        render_fps = _validate_integer(render_fps, "render_fps")
        if render_fps < 1:
            raise ValueError("render_fps must be positive.")

        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": render_fps}
        self._pygame = None
        self._screen = None
        self._clock = None
        self._font = None
        self._window_closed = False
        self._episode_history = []
        self._display_state = None
        self._visited = set()
        self._last_action = None
        self._last_reward = 0
        self._episode_steps = 0
        self._episode_return = 0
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
        self._display_state = 0
        self._visited = {0}
        self._last_action = None
        self._last_reward = 0
        self._episode_steps = 0
        self._episode_return = 0
        if self.render_mode == "human":
            self.render()
        return self.state, {}

    def step(self, action):

        if self.state is None:
            raise gym.error.ResetNeeded("Call reset() before step().")
        if self._terminated:
            raise gym.error.ResetNeeded("Episode has ended; call reset() before step().")
        next_state, reward, terminated = self.run_one_step(self.state, action)
        self._display_state = self.state if terminated else next_state
        self._visited.add(self._display_state)
        self._last_action = int(action)
        self._last_reward = reward
        self._episode_steps += 1
        self._episode_return += reward
        self.state = self.n if terminated else next_state
        self._terminated = terminated
        if terminated:
            self._episode_history.append({
                "length": self._episode_steps,
                "return": self._episode_return,
                "success": reward == 1,
                "visited_states": tuple(sorted(self._visited)),
            })
        if self.render_mode == "human":
            self.render()
        return self.state, reward, terminated, False, {}


    def render(self):

        if self.render_mode is None:
            return None
        if self.state is None:
            raise gym.error.ResetNeeded("Call reset() before render().")
        if self.render_mode == "human" and self._window_closed:
            return None
        if self._pygame is None:
            try:
                import pygame
            except ImportError as exc:
                raise gym.error.DependencyNotInstalled(
                    "Rendering requires pygame: python -m pip install pygame"
                ) from exc
            self._pygame = pygame
        pygame = self._pygame
        if self._screen is None:
            pygame.font.init()
            self._font = pygame.font.Font(None, 25)
            if self.render_mode == "human":
                pygame.display.init()
                self._screen = pygame.display.set_mode((960, 320))
                pygame.display.set_caption("Blind Cliffwalk")
                self._clock = pygame.time.Clock()
            else:
                self._screen = pygame.Surface((960, 320))
        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    self.close()
                    return None

        screen = self._screen
        screen.fill((0, 0, 0))
        white, gray = (235, 235, 235), (75, 75, 85)
        blue, red, green = (65, 165, 255), (245, 95, 95), (90, 220, 140)
        outcome = "Walking"
        color = blue
        if self._terminated:
            outcome = "Success" if self._last_reward == 1 else "Fell off"
            color = green if self._last_reward == 1 else red

        def text(message, position, color=white):
            screen.blit(self._font.render(message, True, color), position)

        text("BLIND CLIFFWALK", (28, 20))
        text(f"State: {self._display_state}   Steps: {self._episode_steps}   "
             f"Action: {self._last_action}   Reward: {self._last_reward}", (28, 56))
        text(outcome, (770, 20), color)
        spacing = 840 / (self.n - 1)
        points = [(round(60 + spacing * state), 170) for state in range(self.n)]
        pygame.draw.line(screen, gray, points[0], points[-1], 2)
        if self._display_state > 0:
            pygame.draw.line(screen, white, points[0], points[self._display_state], 3)
        radius = max(3, min(9, int(spacing / 4)))
        label_stride = max(1, (self.n + 15) // 16)
        for state, position in enumerate(points):
            pygame.draw.circle(screen, white if state in self._visited else gray,
                               position, radius)
            if state % label_stride == 0 or state == self.n - 1:
                text(str(state), (position[0] - 5, 134))
        agent_position = points[self._display_state]
        if self._terminated and self._last_reward == 0:
            fallen_position = (agent_position[0], agent_position[1] + 50)
            pygame.draw.line(screen, red, agent_position, fallen_position, 2)
            agent_position = fallen_position
        pygame.draw.circle(screen, color, agent_position, 14)
        text("White: visited   Gray: unreached   Blue: agent   Green: success   Red: failure",
             (28, 274))

        if self.render_mode == "rgb_array":
            return np.transpose(pygame.surfarray.array3d(screen), (1, 0, 2)).copy()
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])
        return None

    def close(self):
        """Release this renderer; human drawing stays disabled after closing."""
        if self._pygame is not None and self._screen is not None:
            if self.render_mode == "human":
                self._pygame.display.quit()
        self._screen = None
        self._clock = None
        self._font = None
        self._window_closed = True

    def analyze_episodes(self):

        if not self._episode_history:
            raise ValueError("No completed episodes. Run episodes before analysis.")
        lengths = np.array([e["length"] for e in self._episode_history], dtype=int)
        returns = np.array([e["return"] for e in self._episode_history], dtype=float)
        successes = np.array([e["success"] for e in self._episode_history], dtype=bool)
        reached = np.zeros(self.n, dtype=int)
        for episode in self._episode_history:
            reached[list(episode["visited_states"])] += 1
        return {
            "num_episodes": len(lengths),
            "episode_lengths": lengths,
            "episode_returns": returns,
            "successes": successes,
            "success_rate": float(successes.mean()),
            "mean_episode_length": float(lengths.mean()),
            "state_reach_counts": reached,
        }

    def plot_analysis(self, *, show=True):

        if not isinstance(show, bool):
            raise TypeError("show must be a boolean.")
        stats = self.analyze_episodes()
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise gym.error.DependencyNotInstalled(
                "Plotting requires matplotlib: python -m pip install matplotlib"
            ) from exc
        lengths, successes = stats["episode_lengths"], stats["successes"]
        bins = np.arange(1, self.n + 1)
        failures = np.bincount(lengths[~successes], minlength=self.n + 1)[1:]
        wins = np.bincount(lengths[successes], minlength=self.n + 1)[1:]
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        axes[0].bar(bins, failures, color="#df6262", label="Failure")
        axes[0].bar(bins, wins, bottom=failures, color="#48a875", label="Success")
        axes[0].set(title="Episode length", xlabel="Actions taken", ylabel="Episodes")
        axes[0].legend()
        axes[1].bar(self.state_space, stats["state_reach_counts"], color="#488ecc")
        axes[1].set(title="Episodes reaching each state", xlabel="State", ylabel="Episodes")
        from matplotlib.ticker import MaxNLocator
        for axis in axes:
            axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        if self.n <= 24:
            axes[0].set_xticks(bins)
            axes[1].set_xticks(self.state_space)
        figure.suptitle(
            f"Blind Cliffwalk | {stats['num_episodes']} episodes | "
            f"Success: {stats['success_rate']:.1%} | "
            f"Mean length: {stats['mean_episode_length']:.2f}"
        )
        if show:
            plt.show()
        return figure, axes

    def clear_analysis(self):
        """Forget completed episode statistics; leave the active episode intact."""
        self._episode_history.clear()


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
    # Use render_mode="human", render_fps=4 to animate each episode.
    env = BlindCliffWalk_environment(n=5)
    num_episodes = 500
    for e in range(num_episodes):
        trajectory = generate_episode(env)
        print(f"Episode {e + 1}: {trajectory}")
    env.close()
    env.plot_analysis()  # Histogram and state-reach chart for completed episodes.
