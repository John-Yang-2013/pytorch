"""
07 - Classification (Binary & Multi-class)
==========================================
Classification is the most common ML task. Learn:
  - Binary classification with sigmoid + BCEWithLogitsLoss
  - Multi-class classification with softmax + CrossEntropyLoss
  - Evaluation metrics: accuracy, confusion matrix

Run: python 07_classification/logistic_classification.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("Classification — Binary and Multi-class")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

torch.manual_seed(42)


# ─────────────────────────────────────────────────────────────
# 1. Binary Classification — Logistic Regression
# ─────────────────────────────────────────────────────────────
print("── 1. Binary Classification (Logistic Regression) ──")

# Dataset: separate two clusters
N = 1000
X0 = torch.randn(N // 2, 2) + torch.tensor([-2.0, -2.0])  # class 0
X1 = torch.randn(N // 2, 2) + torch.tensor([2.0, 2.0])    # class 1
X = torch.cat([X0, X1], dim=0)
y = torch.cat([torch.zeros(N // 2), torch.ones(N // 2)])  # float for BCE

# Normalize
X = (X - X.mean(0)) / X.std(0)

# Split
split = int(0.8 * N)
X_train, X_test = X[:split].to(device), X[split:].to(device)
y_train, y_test = y[:split].to(device), y[split:].to(device)

train_loader = DataLoader(
    TensorDataset(X_train, y_train), batch_size=64, shuffle=True
)


class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),  # single output — NO sigmoid here
        )

    def forward(self, x):
        return self.net(x).squeeze(1)  # shape (batch,)


model = BinaryClassifier().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# BCEWithLogitsLoss = sigmoid + BCE combined (numerically stable)
loss_fn = nn.BCEWithLogitsLoss()

for epoch in range(30):
    model.train()
    for X_b, y_b in train_loader:
        logits = model(X_b)
        loss = loss_fn(logits, y_b)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Evaluate
model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    test_probs = torch.sigmoid(test_logits)   # convert to probabilities
    test_preds = (test_probs > 0.5).long()    # threshold at 0.5
    test_labels = y_test.long()

    accuracy = (test_preds == test_labels).float().mean()
    print(f"Binary Classifier Test Accuracy: {accuracy:.2%}")
    print(f"Sample probabilities (first 5): {test_probs[:5].tolist()}")
    print(f"Predicted labels (first 5):     {test_preds[:5].tolist()}")
    print(f"True labels (first 5):          {test_labels[:5].tolist()}")


# ─────────────────────────────────────────────────────────────
# 2. Multi-class Classification
# ─────────────────────────────────────────────────────────────
print("\n── 2. Multi-class Classification ──")

# 4-class dataset in 2D space (4 quadrant clusters)
N = 2000
centers = [(-3, -3), (3, -3), (-3, 3), (3, 3)]
Xs, ys = [], []
for i, (cx, cy) in enumerate(centers):
    Xi = torch.randn(N // 4, 2) + torch.tensor([cx, cy], dtype=torch.float)
    Xs.append(Xi)
    ys.append(torch.full((N // 4,), i, dtype=torch.long))

X = torch.cat(Xs, dim=0)
y = torch.cat(ys, dim=0)
X = (X - X.mean(0)) / X.std(0)

# Shuffle data
perm = torch.randperm(N)
X, y = X[perm], y[perm]

split = int(0.8 * N)
X_train, X_test = X[:split].to(device), X[split:].to(device)
y_train, y_test = y[:split].to(device), y[split:].to(device)

train_loader = DataLoader(
    TensorDataset(X_train, y_train), batch_size=64, shuffle=True
)


class MultiClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),   # 4 outputs = 4 class logits
            # NO softmax here — CrossEntropyLoss handles it
        )

    def forward(self, x):
        return self.net(x)


model = MultiClassifier(num_classes=4).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()  # works directly on logits + integer labels

for epoch in range(40):
    model.train()
    for X_b, y_b in train_loader:
        logits = model(X_b)           # shape (batch, 4)
        loss = loss_fn(logits, y_b)   # y_b must be integer class indices
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Evaluate
model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    test_probs = torch.softmax(test_logits, dim=1)  # convert to probabilities
    test_preds = test_logits.argmax(dim=1)           # predicted class index

    accuracy = (test_preds == y_test).float().mean()
    print(f"Multi-class Test Accuracy: {accuracy:.2%}")
    print(f"\nSample (first 5):")
    print(f"  Logits:  {test_logits[:3].cpu().tolist()}")
    print(f"  Probs:   {test_probs[:3].cpu().tolist()}")
    print(f"  Predicted: {test_preds[:5].cpu().tolist()}")
    print(f"  True:      {y_test[:5].cpu().tolist()}")


# ─────────────────────────────────────────────────────────────
# 3. Evaluation Metrics
# ─────────────────────────────────────────────────────────────
print("\n── 3. Evaluation Metrics ──")

# All predictions collected
all_preds = test_preds.cpu()
all_labels = y_test.cpu()
num_classes = 4

# Confusion Matrix (manual)
conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
for true, pred in zip(all_labels, all_preds):
    conf_matrix[true, pred] += 1

print(f"Confusion Matrix (rows=true, cols=predicted):")
print(conf_matrix)

# Per-class metrics
print("\nPer-class metrics:")
for c in range(num_classes):
    tp = conf_matrix[c, c].item()
    fp = conf_matrix[:, c].sum().item() - tp
    fn = conf_matrix[c, :].sum().item() - tp
    tn = conf_matrix.sum().item() - tp - fp - fn

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    print(f"  Class {c}: Precision={precision:.3f}, "
          f"Recall={recall:.3f}, F1={f1:.3f}")

# Overall accuracy
overall_acc = conf_matrix.diagonal().sum().float() / conf_matrix.sum()
print(f"\nOverall Accuracy: {overall_acc:.2%}")


# ─────────────────────────────────────────────────────────────
# 4. Practical Tips for Classification
# ─────────────────────────────────────────────────────────────
print("\n── 4. Classification Tips ──")
print("""
Key rules:
  Binary:     output = 1 neuron, loss = BCEWithLogitsLoss
  Multi-class: output = N neurons (N=num classes), loss = CrossEntropyLoss
  Multi-label: output = N neurons, loss = BCEWithLogitsLoss (per-class binary)

For probabilities at inference:
  Binary:      torch.sigmoid(logits) → [0, 1]
  Multi-class: torch.softmax(logits, dim=1) → sums to 1
  Prediction:  logits.argmax(dim=1) (skips softmax, same result)

Label encoding for CrossEntropyLoss:
  - Labels must be torch.long (int64), NOT one-hot encoded
  - Range: [0, num_classes - 1]

Common mistakes:
  ✗ Applying sigmoid before BCEWithLogitsLoss (double-sigmoid)
  ✗ Using CrossEntropyLoss with float labels instead of long
  ✗ Forgetting to disable Dropout during eval (model.eval())
""")


print("\n" + "=" * 60)
print("✓ Classification complete! Move on to: 08_cnn/")
print("=" * 60)
