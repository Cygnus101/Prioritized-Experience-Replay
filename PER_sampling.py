
import numpy as np

# Example TD errors from five stored experiences
td_errors = np.array([0.2, 1.5, 0.5, 2.0, 0.1])

alpha = 0.6
epsilon = 0.01

# Calculate priorities
priorities = np.abs(td_errors) + epsilon

# Calculate sampling probabilities
probabilities = priorities ** alpha
probabilities = probabilities / np.sum(probabilities)

print("Prioritized Experience Replay\n")

for i in range(len(td_errors)):
    print(f"Experience {i + 1}")
    print(f"  TD Error: {td_errors[i]}")
    print(f"  Sampling Probability: {probabilities[i]:.4f}")

# Sample three experiences based on their priorities
sampled_indices = np.random.choice(
    len(td_errors),
    size=3,
    p=probabilities
)

print("\nSampled Experience Indices:", sampled_indices)
