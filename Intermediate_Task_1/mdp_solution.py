STATES = [1, 2, 3, 4, 5, "T"]
ACTIONS = ["Right", "Wrong"]

INITIAL_STATE = 1
GAMMA = 0.8
THETA = 1e-10

def transition(state, action):
    if state == "T":
        return "T"
    if action == "Right":
        if state < 5:
            return state + 1
        else:
            return "T"
    if action == "Wrong":
        return "T"

def reward(state, action):
    if state == 5 and action == "Right":
        return 1
    return 0

def calculate_action_value(state, action, values):
    next_state = transition(state, action)
    immediate_reward = reward(state, action)

    action_value = (immediate_reward + GAMMA * values[next_state])

    return action_value

def value_iteration():
    values = {}

    for state in STATES:
        values[state] = 0.0

    iteration = 0

    while True:
        old_values = values.copy()

        for state in STATES:
            if state == "T":
                continue
            action_values = []

            for action in ACTIONS:
                value = calculate_action_value(state, action, old_values)
                action_values.append(value)
            
            values[state] = max(action_values)

        iteration += 1
        delta = 0.0

        for state in STATES:
            change = abs(values[state] - old_values[state])

            if change > delta:
                delta = change

        print(f"Iteration {iteration}: {values}")
        
        if delta < THETA:
            break

    return values

def extract_policy(values):
    policy = {}

    for state in STATES:
        if state == "T":
            continue

        best_action = None
        best_value = float("-inf")

        for action in ACTIONS:
            action_value = calculate_action_value(state, action, values)

            if action_value > best_value:
                best_value = action_value
                best_action = action

        policy[state] = best_action

    return policy

if __name__ == "__main__":

    optimal_values = value_iteration()
    optimal_policy = extract_policy(optimal_values)

    print("\nOptimal State Values:")
    
    for state in STATES:
        print(f"V({state}) = {optimal_values[state]:.4f}")

    print("\nOptimal Policy:")

    for state in STATES:
        if state != "T":
            print(f"State {state}: {optimal_policy[state]}")
