# AI USE:
# AI used to assit in metrics retrieval and calculation

import pandas as pd
import numpy as np
import tensorflow as tf
import tensorflow_decision_forests as tfdf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("combined_data.csv")
data = data.dropna()

data = data.drop(columns=["planet_id"])  

train_df, test_df = train_test_split(data, test_size=0.2, random_state=42, stratify=data["disposition"])

train_ds = tfdf.keras.pd_dataframe_to_tf_dataset(train_df, label="disposition")
test_ds = tfdf.keras.pd_dataframe_to_tf_dataset(test_df, label="disposition")

model = tfdf.keras.RandomForestModel(task=tfdf.keras.Task.CLASSIFICATION) # 300 trees, 

model.fit(train_ds)
model.save("models/decision_forest.keras")
print("model saved")
print(model.summary())

evaluation = model.evaluate(test_ds, return_dict=True)
print("Evaluation:", evaluation)

# Manual evaluation (accuracy + confusion matrix)
predictions = model.predict(test_ds)
inspector = model.make_inspector()
label_classes = inspector.label_classes()

# Convert probabilities to predicted classes
if predictions.ndim == 1:
    # Binary classification
    pred_labels = (predictions >= 0.5).astype(int)
else:
    pred_labels = np.argmax(predictions, axis=1)

# Map numeric labels to string classes 
if label_classes is not None and isinstance(label_classes[0], str):
    pred_labels = [label_classes[i] for i in pred_labels]

y_true = test_df["disposition"].values

print("\nManual Accuracy:", accuracy_score(y_true, pred_labels))
print("\nClassification Report:\n", classification_report(y_true, pred_labels))