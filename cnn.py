# AI USE:
# AI used to assit in metrics retrieval

import numpy as np 
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from models import ResNet18_1D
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
epochs = 25
learning_rate = 0.0001
batch_size = 64
model_name = "cnn_e25_lr_0001_b64"
input_shape = X_train.shape[1]
num_classes =  3 


# FOR TORCH BASED STUFF 
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

model = ResNet18_1D(input_shape, num_classes)

criterion = nn.CrossEntropyLoss()  # for multi-class classification
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

def train_model(model, train_loader, criterion, optimizer, epochs=20, val_loader=None):
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch, y_batch
            optimizer.zero_grad()

            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total

        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_acc)

        if val_loader:
            val_loss, val_acc = evaluate_model(model, val_loader, criterion)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_acc)
            print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f}, acc: {epoch_acc:.4f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}")
        else:
            print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f}, acc: {epoch_acc:.4f}")
    return history

# Evaluation function
def evaluate_model(model, data_loader, criterion):
    model.eval()
    running_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch, y_batch
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)
            running_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

    return running_loss / total, correct / total

# For metrics
def get_predictions(model, data_loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            outputs = model(X_batch).squeeze()
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    return np.array(all_preds), np.array(all_labels)

print("training start...")
history = train_model(model, train_loader, criterion, optimizer, epochs=epochs, val_loader=test_loader)

# Final evaluation on test set
test_loss, test_acc = evaluate_model(model, test_loader, criterion)
print(f"Test Accuracy: {test_acc:.4f}")

# Save model
torch.save(model.state_dict(), "models/" + model_name + ".pt")

# Get predictions and true labels
y_pred, y_true = get_predictions(model, test_loader)

# Compute metrics
precision = precision_score(y_true, y_pred, average='macro')   # or 'weighted'
recall = recall_score(y_true, y_pred, average='macro')
f1 = f1_score(y_true, y_pred, average='macro')

print(f"\nTest Results:")
print(f"Accuracy:  {test_acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

# Print a detailed classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]))

# Show confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# Plot training history
plt.figure(figsize=(10,4))
epochs_range = range(0, epochs)
plt.plot(epochs_range, history["loss"], 'b-', label='Training Loss')
plt.plot(epochs_range, history["val_loss"], 'r-', label='Validation Loss')
plt.plot(epochs_range, history["accuracy"], 'b--', label='Training Accuracy')
plt.plot(epochs_range, history["val_accuracy"], 'r--', label='Validation Accuracy')
plt.title('Training Stats')
plt.xlabel('Epochs')
plt.ylabel('Metrics')
plt.legend()
plt.tight_layout()
plt.savefig("figs/" + model_name + "_" + str(epochs) + ".png")









