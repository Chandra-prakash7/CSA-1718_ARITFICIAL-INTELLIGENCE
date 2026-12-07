from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

data = load_iris()
X, y = data.data, data.target

model = DecisionTreeClassifier()
model.fit(X, y)

print("Prediction:", model.predict([[5.1, 3.5, 1.4, 0.2]]))
print("Accuracy:", model.score(X, y))