import numpy as np

# States and Transition Probability Matrix
states = ["Sunny", "Rainy"]
transition_matrix = np.array([
    [0.8, 0.2],  # Sunny -> [Sunny, Rainy]
    [0.4, 0.6]   # Rainy -> [Sunny, Rainy]
])

def predict_sequence(start_state, steps=8):
    current = start_state
    sequence = [current]
    for _ in range(steps):
        idx = states.index(current)
        current = np.random.choice(states, p=transition_matrix[idx])
        sequence.append(current)
    return sequence

print("Predicted Markov Chain Sequence:")
print(" -> ".join(predict_sequence("Sunny")))
