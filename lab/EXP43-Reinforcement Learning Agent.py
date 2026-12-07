import numpy as np
import random

# Simple 1D Environment: States 0-4, Goal at State 4
n_states, n_actions = 5, 2  # Actions: 0 = Left, 1 = Right
q_table = np.zeros((n_states, n_actions))
alpha, gamma, epsilon = 0.5, 0.9, 0.1

for episode in range(100):
    state = 0
    while state < n_states - 1:
        action = random.choice([0, 1]) if random.random() < epsilon else np.argmax(q_table[state])
        next_state = max(0, state - 1) if action == 0 else min(n_states - 1, state + 1)
        reward = 10 if next_state == n_states - 1 else -1
        q_table[state, action] += alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state, action])
        state = next_state

print("Trained Q-Table:\n", np.round(q_table, 2))
print("Optimal Policy (0=Left, 1=Right):", np.argmax(q_table, axis=1))
