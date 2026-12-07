
from sklearn.datasets import make_classification
from sklearn.svm import SVC

# Generate dataset
X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_classes=2,
    random_state=42
)

# Train SVM model
model = SVC(kernel='linear')
model.fit(X, y)

# Predict output
print("Prediction:", model.predict(X[:5]))
print("Accuracy:", model.score(X, y))
