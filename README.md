# Prioritized Experience Replay (PER)

**Course Project | AVD894: Reinforcement Learning | 2026**

## Team Members

1. Bhola Kant
2. Adithya K G
3. Rajath Rajesh
4. Kabir Pol

## Original Paper

**Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016).** *Prioritized Experience Replay.* International Conference on Learning Representations (ICLR).

[Paper (arXiv:1511.05952)](https://arxiv.org/abs/1511.05952)

## Project Overview

Experience Replay is a technique used in reinforcement learning to improve training stability and sample efficiency by storing past transitions and reusing them during learning.

Traditional experience replay samples transitions uniformly, treating every experience as equally important. However, some transitions contain significantly more useful information for learning than others.

**Prioritized Experience Replay (PER)** addresses this limitation by sampling transitions according to their importance, typically estimated using the magnitude of their Temporal Difference (TD) error.

This project aims to study, implement, and evaluate Prioritized Experience Replay, with a focus on understanding its theoretical foundations and investigating its effect on learning efficiency compared to uniform experience replay.

## Objectives

- Understand the mathematical formulation and motivation behind Prioritized Experience Replay.
- Formulate a simplified reinforcement learning problem as a Markov Decision Process (MDP).
- Implement Value Iteration or Policy Iteration to solve the simplified MDP.
- Develop a simulation environment for evaluating reinforcement learning algorithms.
- Implement and compare uniform and prioritized experience replay.
- Analyze learning efficiency, convergence, and performance.

## Project Roadmap

### Task 1: MDP Formulation and Solution

- Study the Blind Cliffwalk environment introduced in the original paper.
- Formulate a simplified discrete-state, discrete-action MDP.
- Define the state space, action space, transition probabilities, reward function, and optimization objective.
- Implement Value Iteration in Python to determine the optimal value function and policy.

### Task 2: Environment Simulation

- Implement a Python simulator for the chosen environment.
- Generate sample trajectories using simple policies.
- Validate the environment's transition and reward dynamics.

### Final Implementation and Evaluation

- Implement a baseline reinforcement learning agent using uniform experience replay.
- Integrate Prioritized Experience Replay.
- Compare learning performance using suitable evaluation metrics.
- Analyze the effects of prioritization and importance-sampling correction.

## Technologies

- Python
- NumPy
- PyTorch 
- Matplotlib
- Gymnasium

## References

1. Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016). *Prioritized Experience Replay.* International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1511.05952
2. Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A.A., Veness, J., Bellemare, M.G., Graves, A.,
Riedmiller, M., Fidjeland, A.K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I.,
King, H., Kumaran, D., Wierstra, D., Legg, S. and Hassabis, D. (2015) 'Human-level control
through deep reinforcement learning', Nature, 518(7540), pp. 529–533.
