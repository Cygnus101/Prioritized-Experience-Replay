
# ============================================================
# AVD894 - Course Project and Term Paper
# Intermediate Task 1
#
# Project: Prioritized Experience Replay
# Environment: Simplified Blind Cliffwalk
# Algorithm: Synchronous Value Iteration
# ============================================================

# ------------------------------------------------------------
# 1. ENVIRONMENT DEFINITION
# ------------------------------------------------------------

# Five operational states and one terminal state
STATES = [1, 2, 3, 4, 5, "Terminal"]

# Two possible actions
ACTIONS = ["Right", "Wrong"]

# Initial state of the agent
INITIAL_STATE = 1

# Discount factor
GAMMA = 0.8

# Value iteration parameters
THETA = 1e-10
MAX_ITERATIONS = 100


# ------------------------------------------------------------
# 2. TRANSITION FUNCTION
# ------------------------------------------------------------

def transition(state, action):

    # Terminal state is absorbing
    if state == "Terminal":
        return "Terminal"

    # Correct action: move to the next state
    if action == "Right":

        if state < 5:
            return state + 1

        else:
            return "Terminal"

    # Incorrect action: terminate the episode
    elif action == "Wrong":
        return "Terminal"


# ------------------------------------------------------------
# 3. REWARD FUNCTION
# ------------------------------------------------------------

def reward(state, action, next_state):

    # Positive reward only after successful completion
    if state == 5 and action == "Right":
        return 1.0

    # All other transitions receive zero reward
    return 0.0


# ------------------------------------------------------------
# 4. VALUE ITERATION
# ------------------------------------------------------------

def value_iteration():

    # Initialize all state values to zero
    V = {}

    for state in STATES:
        V[state] = 0.0

    print("INITIAL VALUE FUNCTION")
    print("---------------------")
    print(V)

    print("\nVALUE ITERATION")
    print("====================")

    # Perform synchronous value updates
    for iteration in range(1, MAX_ITERATIONS + 1):

        # Store the previous iteration's values
        old_V = V.copy()

        # Create a new value function
        new_V = old_V.copy()

        # Terminal state always has value zero
        new_V["Terminal"] = 0.0

        # Update each operational state
        for state in STATES:

            if state == "Terminal":
                continue

            action_values = []

            # Evaluate every possible action
            for action in ACTIONS:

                next_state = transition(state, action)

                immediate_reward = reward(
                    state, action, next_state
                )

                # Bellman update for deterministic transitions
                q_value = (
                    immediate_reward
                    + GAMMA * old_V[next_state]
                )

                action_values.append(q_value)

            # Select the maximum action value
            new_V[state] = max(action_values)

        # Calculate the maximum change in state values
        delta = 0.0

        for state in STATES:
            change = abs(new_V[state] - old_V[state])

            if change > delta:
                delta = change

        # Update the value function
        V = new_V

        # Display values after this iteration
        print(f"\nIteration {iteration}")

        for state in STATES:
            print(f"V({state}) = {V[state]:.6f}")

        print(f"Maximum change = {delta:.10f}")

        # Stop when the values have converged
        if delta < THETA:
            print("\nValue iteration has converged.")
            break

    return V


# ------------------------------------------------------------
# 5. OPTIMAL POLICY EXTRACTION
# ------------------------------------------------------------

def extract_policy(V):

    policy = {}

    for state in STATES:

        if state == "Terminal":
            continue

        action_values = {}

        # Calculate the value of each action
        for action in ACTIONS:

            next_state = transition(state, action)

            immediate_reward = reward(
                state, action, next_state
            )

            action_values[action] = (
                immediate_reward
                + GAMMA * V[next_state]
            )

        # Select the action with the highest value
        best_action = max(
            action_values,
            key=action_values.get
        )

        policy[state] = best_action

    return policy


# ------------------------------------------------------------
# 6. DISPLAY FINAL RESULTS
# ------------------------------------------------------------

if __name__ == "__main__":

    # Run Value Iteration
    optimal_values = value_iteration()

    # Extract the optimal policy
    optimal_policy = extract_policy(optimal_values)

    # Display optimal state values
    print("\n===================================")
    print("FINAL OPTIMAL VALUE FUNCTION")
    print("===================================")

    for state in STATES:
        print(
            f"V*({state}) = {optimal_values[state]:.4f}"
        )

    # Display optimal policy
    print("\n===================================")
    print("OPTIMAL POLICY")
    print("===================================")

    for state, action in optimal_policy.items():
        print(f"State {state}: {action}")

    # Display initial state value
    print("\n===================================")
    print("INITIAL STATE RESULT")
    print("===================================")

    print(
        f"Initial State: {INITIAL_STATE}"
    )

    print(
        f"Optimal Value: {optimal_values[INITIAL_STATE]:.4f}"
    )

    print(
        f"Optimal Action: {optimal_policy[INITIAL_STATE]}"
    )
