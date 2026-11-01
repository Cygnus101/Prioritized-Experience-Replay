import numpy as np
import matplotlib.pyplot as plt

class BlindCliffWalk_environment:
    def __init__(self, n):

        if n < 2:
            raise ValueError("Number of states must be at least 2.")
        
        self.n = n
        self.state_space = np.array([i for i in range(n)])
        self.action_space = np.array([0, 1])
        self.reward_matrix = np.zeros((n, 2))
        self.reward_matrix[n - 1, (n - 1) % 2] = 1

    def run_one_step(self, state, action):
        correct = state % 2
        if action != correct:
            return None, 0, True
        if state == self.n - 1:
            return None, 1, True
        reward = self.reward_matrix[state, action]
        return state + 1, reward, False

def generate_episode(env):              
    state = 0
    done = False
    trajectory = []

    while not done:
        action = np.random.choice(env.action_space)
        next_state, reward, done = env.run_one_step(state, action)
        trajectory.append((state, action, reward, next_state, done))
        state = next_state

    return trajectory

env = BlindCliffWalk_environment(n=5)

num_episodes = 500
for e in range(num_episodes):
    
    trajectory = generate_episode(env)
    
    print(f"Episode {e + 1}: {trajectory}")