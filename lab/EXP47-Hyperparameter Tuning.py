import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

# Load dataset
X, y = load_iris(return_X_y=True)

# Define parameter grid and perform Grid Search
param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
grid = GridSearchCV(SVC(), param_grid, cv=3)
grid.fit(X, y)

print("Best Parameters:", grid.best_params_)
print("Best Cross-Validation Score:", round(grid.best_score_, 4))
