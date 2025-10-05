from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd
import joblib

# Load your data
data = pd.read_csv("combined_data.csv").dropna()

X = data.drop(columns=["disposition", "planet_id"])  # drop string IDs
y = data["disposition"]
target_names = [str(c) for c in sorted(y.unique())]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Base estimator (shallow tree)
base_tree = DecisionTreeClassifier(random_state=42)

# AdaBoost
ada = AdaBoostClassifier(estimator=base_tree, 
                        random_state=42,
                        n_estimators=800,       # number of weak learners
                        learning_rate=0.5,      # controls contribution of each tree
                        )

ada.fit(X_train, y_train)

y_pred = ada.predict(X_test)
joblib.dump(ada, 'models/ada_boost_tree.pkl')
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=target_names))
