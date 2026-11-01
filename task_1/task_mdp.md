# Intermediate Task 1: Problem Statement & Formal MDP Formulation

**Course:** AVD894 - Course Project and Term Paper  
**Selected Paper:** Prioritized Experience Replay (Schaul et al., ICLR 2016)  
**Environment Blueprint:** The Simplified Blind Cliffwalk Domain  

---

## 1. Problem Solved in the Paper
Online reinforcement learning agents traditionally store transition tuples $(s, a, r, s')$ in a sliding-window replay memory and sample them **uniformly at random** to compute gradient updates. The core problem solved by this paper is the **severe sample inefficiency of uniform replay in environments with sparse rewards**. 

Under a uniform sampling strategy, rare success transitions that provide vital reward signals are replayed at the exact same low frequency with which they were experienced. As a result, the agent wastes massive amounts of computation processing highly redundant, uninformative failure paths. 

The paper introduces **Prioritized Experience Replay (PER)**, a framework that prioritizes transitions based on the absolute magnitude of their Temporal-Difference (TD) error ($|\delta|$). This allows the agent to focus its computational resources on "surprising" transitions where the expected learning progress is highest, significantly accelerating convergence.

---

## 2. Derivation of the Simplified Tabular MDP
The original paper evaluates PER in a deep value-based reinforcement learning setting (DQN) across high-dimensional Atari 2600 screen matrices where the state representation is continuous and non-linear. 

To evaluate the mathematical limits of uniform sampling versus prioritized sampling, Section 3.1 of the paper abstracts this complex setup into an artificial environment called the **"Blind Cliffwalk"**. We obtain a discrete-state, discrete-action MDP from the paper's complex deep RL domain through the following explicit simplifications:

1.  **State Space Discretization & Dimension Reduction:** The infinite, continuous pixel space of a neural network environment is reduced to a single-dimension linear path containing a finite set of $n = 5$ operational states.
2.  **Action Space Reduction:** The high-dimensional action spaces of complex control tasks are compressed into just two discrete actions: a "correct" action that progresses the sequence, and an "incorrect" action that fails.
3.  **Deterministic Simplification:** Environmental stochasticity is eliminated. Transition probabilities are made completely deterministic ($1.0$ or $0.0$) to isolate the sampling behavior from environmental noise.
4.  **Known Structural Parameters:** We assume the underlying topology of the system is completely known to enable exact dynamic programming computations.

---

## 3. Mathematical MDP Formulation
Using these structural abstractions for a path length of $n = 5$, the discrete MDP is formally defined by the tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:

*   **State Space ($\mathcal{S}$):** Five sequence-tracking states and one absorbing terminal state.
    $$\mathcal{S} = \{1, 2, 3, 4, 5, \text{Terminal}\}$$
*   **Action Space ($\mathcal{A}$):** 
    $$\mathcal{A} = \{\text{"Right"}, \text{"Wrong"}\}$$
*   **Transition Probability Dynamics ($\mathcal{P}$):**
    *   For progression states $s \in \{1, 2, 3, 4\}$:
        $$P(s+1 \mid s, \text{"Right"}) = 1.0$$
        $$P(\text{Terminal} \mid s, \text{"Wrong"}) = 1.0$$
    *   For the boundary sequence state $s = 5$:
        $$P(\text{Terminal} \mid 5, \text{"Right"}) = 1.0$$
        $$P(\text{Terminal} \mid 5, \text{"Wrong"}) = 1.0$$
*   **Reward Function ($\mathcal{R}$):** Completely sparse feedback, awarded only upon successful sequence termination.
    $$\mathcal{R}(s, a, s') = \begin{cases} +1.0 & \text{if } s = 5, a = \text{"Right"}, s' = \text{Terminal} \\ 0.0 & \text{otherwise} \end{cases}$$
*   **Discount Factor ($\gamma$):** Set dynamically relative to environment depth to ensure stable value scaling ($1 - 1/n$):
    $$\gamma = 1 - \frac{1}{5} = 0.8$$

---

## 4. Step-by-Step Value Iteration Solution
The agent’s goal is to compute the optimal state-value function $V^*(s)$ satisfying the Bellman Optimality Equation:
$$V^*(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \left[ \mathcal{R}(s, a, s') + \gamma V^*(s') \right]$$

Initializing $V_0(s) = 0.0$ for all states, the analytical values propagate backward from the terminal goal boundary at each discrete update step:

1.  **Iteration 1:** Only the boundary state registers the $+1.0$ goal return.
    $$V_1(5) = \max(1.0 + 0.8(0), 0.0 + 0.8(0)) = 1.0$$
2.  **Iteration 2:** Value backs up to the preceding state.
    $$V_2(4) = \max(0.0 + 0.8 \cdot V_1(5), 0) = 0.8 \cdot 1.0 = 0.8$$
3.  **Iteration 3:** 
    $$V_3(3) = \max(0.0 + 0.8 \cdot V_2(4), 0) = 0.8 \cdot 0.8 = 0.64$$
4.  **Iteration 4:** 
    $$V_4(2) = \max(0.0 + 0.8 \cdot V_3(3), 0) = 0.8 \cdot 0.64 = 0.512$$
5.  **Iteration 5:** The solution converges back to the entry state.
    $$V_5(1) = \max(0.0 + 0.8 \cdot V_4(2), 0) = 0.8 \cdot 0.512 = 0.4096$$

### Converged True Value Function ($V^*$)
$$V^*(1) = 0.4096, \quad V^*(2) = 0.5120, \quad V^*(3) = 0.6400, \quad V^*(4) = 0.8000, \quad V^*(5) = 1.0000$$

**Derived Optimal Policy ($\pi^*$):** $\pi^*(s) = \text{"Right"}$ for all valid states $s \in \{1, 2, 3, 4, 5\}$.
