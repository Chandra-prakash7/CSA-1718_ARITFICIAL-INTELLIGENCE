
from sklearn.neural_network import MLPClassifier

# Training data (OR gate)
X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 1]

# Create the feed forward neural network
model = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation='relu',
    solver='lbfgs',
    max_iter=2000,
    random_state=1
)

# Train the model
model.fit(X, y)

# Get user input
a = int(input("Enter first input (0 or 1): "))
b = int(input("Enter second input (0 or 1): "))

# Predict output
result = model.predict([[a, b]])

print("Predicted output:", result[0])
