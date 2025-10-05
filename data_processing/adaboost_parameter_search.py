from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

# Load your data
data = pd.read_csv("combined_data.csv").dropna()

X = data.drop(columns=["disposition", "planet_id"])  # drop string IDs
y = data["disposition"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Base estimator (shallow tree)
base_tree = DecisionTreeClassifier(random_state=42)

# AdaBoost
ada = AdaBoostClassifier(estimator=base_tree, random_state=42)

# Define grid of hyperparameters
param_grid = {
    "n_estimators": [100, 200, 300, 400, 500, 600, 700, 800, 1000],
    "learning_rate": [0.0001, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
    "estimator__max_depth": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
}

# Grid Search (5-fold cross-validation)
grid_search = GridSearchCV(
    ada,
    param_grid,
    scoring="accuracy",
    cv=5,
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Accuracy:", grid_search.best_score_)

# Evaluate best model on test set
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))