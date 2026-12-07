import numpy as np

# Problem: Solve XOR logic gate
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

# Neural Network forward pass (2 inputs -> 4 hidden -> 1 output = 17 weights)
def predict(weights, x):
    w1, b1 = weights[:8].reshape(2, 4), weights[8:12]
    w2, b2 = weights[12:16].reshape(4, 1), weights[16]
    h = 1 / (1 + np.exp(-(x @ w1 + b1)))
    return (1 / (1 + np.exp(-(h @ w2 + b2)))).ravel()

def fitness(weights):
    preds = predict(weights, X)
    return -np.mean((preds - y) ** 2)

# Genetic Algorithm to evolve weights
num_weights = 17
population = [np.random.randn(num_weights) for _ in range(30)]

for _ in range(50):
    population.sort(key=fitness, reverse=True)
    parents = population[:10]
    population = parents + [p + np.random.randn(num_weights) * 0.2 for p in parents for _ in range(2)]

best = max(population, key=fitness)
print("Best MSE Loss:", round(-fitness(best), 4))
print("Predictions:", np.round(predict(best, X), 2))
print("Actual Target:", y)
