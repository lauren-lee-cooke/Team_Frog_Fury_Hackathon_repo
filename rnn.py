# AI USE:
# AI used to assit in metrics retrieval

import numpy as np 
import pandas as pd
import keras
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from models import rnn
import matplotlib.pyplot as plt

data = pd.read_csv("combined_data.csv")
data = data.dropna()

# split data into "CONFIRMED": 0, "CANDIDATE": 1, "FALSE POSITIVE": 2
# so can make sure have similar amount in each set

# Define features and labels
x = data.drop(columns=["disposition", "planet_id"])
y = data["disposition"]

# Split while preserving class balance
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=22, stratify=y)

X_train = X_train.values[..., np.newaxis]  # (samples, data, 1)
X_test = X_test.values[..., np.newaxis]

print("Training set:", X_train.shape)
print("Test set:", X_test.shape)

# NOW MODEL STUFF
epochs = 5
learning_rate = 0.0001
batch_size = 64
model_name = "rnn_e5_lr_0001_b64"
input_shape = X_train.shape[1]
num_classes =  3 

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

model = rnn(input_shape, num_classes)

model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.2)
model.save( model_name +".keras")

loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc:.3f}")

loss = history.history['loss']
val_loss = history.history['val_loss']
accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
epochs = range(1, len(loss) + 1)

plt.figure(figsize=(10,4))
plt.plot(epochs, loss, 'b-', label='Training Loss')
plt.plot(epochs, val_loss, 'r-', label='Validation Loss')
plt.plot(epochs, accuracy, 'b-', label='Training Accuracy')
plt.plot(epochs, val_accuracy, 'r-', label='Validation Accuracy')
plt.title('Training Stats')
plt.xlabel('Epochs')
plt.ylabel('Metrics')
plt.legend()
plt.tight_layout()
plt.savefig("figs/" + model_name + "_" + str(epochs) + ".png")

import numpy as np 
import pandas as pd
import keras
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from models import rnn
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, confusion_matrix
import seaborn as sns

# Load data
data = pd.read_csv("combined_data.csv")
data = data.dropna()

# Define features and labels
x = data.drop(columns=["disposition", "planet_id"])
y = data["disposition"]

# Split while preserving class balance
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=22, stratify=y
)

X_train = X_train.values[..., np.newaxis]  # (samples, data, 1)
X_test = X_test.values[..., np.newaxis]

print("Training set:", X_train.shape)
print("Test set:", X_test.shape)

# Model parameters
epochs = 20
learning_rate = 0.0001
batch_size = 64
model_name = "rnn_e20_lr_0001_b64"
input_shape = X_train.shape[1]
num_classes = 3

# One-hot encode labels
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

# Build and compile model
model = rnn(input_shape, num_classes)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# Train
history = model.fit(
    X_train, y_train_cat, epochs=epochs, batch_size=batch_size, validation_split=0.2
)
model.save("models/" + model_name + ".keras")

# Evaluate
loss, acc = model.evaluate(X_test, y_test_cat)
print(f"\nTest Accuracy: {acc:.3f}")

# Plot training stats
loss_vals = history.history["loss"]
val_loss = history.history["val_loss"]
accuracy = history.history["accuracy"]
val_accuracy = history.history["val_accuracy"]
epochs_range = range(1, len(loss_vals) + 1)

plt.figure(figsize=(10,4))
plt.plot(epochs_range, loss_vals, 'b-', label='Training Loss')
plt.plot(epochs_range, val_loss, 'r-', label='Validation Loss')
plt.plot(epochs_range, accuracy, 'b--', label='Training Accuracy')
plt.plot(epochs_range, val_accuracy, 'r--', label='Validation Accuracy')
plt.title('Training Stats')
plt.xlabel('Epochs')
plt.ylabel('Metrics')
plt.legend()
plt.tight_layout()
plt.savefig("figs/" + model_name + "_" + str(epochs) + ".png")


# Precision, Recall, F1, Confusion Matrix

# Get predicted class indices
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test_cat, axis=1)

# Compute metrics
precision = precision_score(y_true, y_pred, average="macro")
recall = recall_score(y_true, y_pred, average="macro")
f1 = f1_score(y_true, y_pred, average="macro")

print("\nDetailed Metrics:")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# Classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]))