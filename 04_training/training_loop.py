"""
04 - The Training Loop
========================
The training loop is the heart of deep learning. This file covers
the complete pattern from data → model → loss → backward → update.

The 5-step cycle every iteration:
  1. Forward pass:  predictions = model(X)
  2. Compute loss:  loss = loss_fn(predictions, y)
  3. Zero gradients: optimizer.zero_grad()
  4. Backward pass: loss.backward()
  5. Update weights: optimizer.step()

Run: python 04_training/training_loop.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("The Training Loop — Complete Pattern")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

torch.manual_seed(42)  # reproducibility


# ─────────────────────────────────────────────────────────────
# 1. Loss Functions
# ─────────────────────────────────────────────────────────────
print("── 1. Loss Functions ──")

# MSELoss — regression
mse = nn.MSELoss()
pred = torch.tensor([2.5, 0.0, 2.0, 8.0])
target = torch.tensor([3.0, -0.5, 2.0, 7.0])
print(f"MSELoss: {mse(pred, target):.4f}")  # mean((pred-target)²)

# CrossEntropyLoss — multi-class classification
# IMPORTANT: expects raw logits (NOT softmax), and integer labels
ce = nn.CrossEntropyLoss()
logits = torch.tensor([[2.0, 0.5, -1.0],    # sample 1: class 0
                        [0.1, 3.0, 0.2]])    # sample 2: class 1
labels = torch.tensor([0, 1])               # true class indices
print(f"CrossEntropyLoss: {ce(logits, labels):.4f}")

# BCEWithLogitsLoss — binary classification (numerically stable)
bce = nn.BCEWithLogitsLoss()
logits_binary = torch.tensor([1.5, -0.5, 2.0, -1.0])
binary_labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
print(f"BCEWithLogitsLoss: {bce(logits_binary, binary_labels):.4f}")

# L1Loss — mean absolute error
l1 = nn.L1Loss()
print(f"L1Loss: {l1(pred, target):.4f}")

# Choosing the right loss:
# Regression → MSELoss or L1Loss
# Binary classification → BCEWithLogitsLoss
# Multi-class classification → CrossEntropyLoss


# ─────────────────────────────────────────────────────────────
# 2. Optimizers
# ─────────────────────────────────────────────────────────────
print("\n── 2. Optimizers ──")

model = nn.Linear(4, 2)

# SGD — Stochastic Gradient Descent
opt_sgd = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam — Adaptive Moment Estimation (most common choice)
opt_adam = optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999))

# AdamW — Adam with proper weight decay (best for transformers/LLMs)
opt_adamw = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# RMSprop — good for RNNs
opt_rms = optim.RMSprop(model.parameters(), lr=1e-3)

# Learning rate schedulers
scheduler = optim.lr_scheduler.StepLR(opt_adam, step_size=10, gamma=0.5)
# Halves LR every 10 epochs

cosine_sched = optim.lr_scheduler.CosineAnnealingLR(opt_adamw, T_max=50)
# Cosine decay — widely used in transformers

print("Optimizers defined: SGD, Adam, AdamW, RMSprop")


# ─────────────────────────────────────────────────────────────
# 3. Complete Training Loop — Regression Example
# ─────────────────────────────────────────────────────────────
print("\n── 3. Complete Training Loop (Regression) ──")

# Synthetic data: y = 2*x1 + 3*x2 - 1 + noise
N = 1000
X = torch.randn(N, 2)
y = 2 * X[:, 0] + 3 * X[:, 1] - 1 + 0.1 * torch.randn(N)
y = y.unsqueeze(1)  # shape (N, 1)

# Train/test split
split = int(0.8 * N)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# DataLoader for batching
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Model
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# Training history
train_losses = []
test_losses = []

NUM_EPOCHS = 30

for epoch in range(NUM_EPOCHS):
    # ── Training phase ──
    model.train()
    epoch_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Step 1: Forward pass
        predictions = model(X_batch)

        # Step 2: Compute loss
        loss = loss_fn(predictions, y_batch)

        # Step 3: Zero gradients (CRITICAL — avoid accumulation)
        optimizer.zero_grad()

        # Step 4: Backward pass
        loss.backward()

        # Step 5: Update weights
        optimizer.step()

        epoch_loss += loss.item()

    avg_train_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # ── Evaluation phase ──
    model.eval()
    eval_loss = 0.0

    with torch.no_grad():   # no gradients needed during eval
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            predictions = model(X_batch)
            eval_loss += loss_fn(predictions, y_batch).item()

    avg_test_loss = eval_loss / len(test_loader)
    test_losses.append(avg_test_loss)

    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch+1:3d}/{NUM_EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Test Loss: {avg_test_loss:.4f}")

print("Training complete!")
print(f"Final train loss: {train_losses[-1]:.4f}")
print(f"Final test loss:  {test_losses[-1]:.4f}")


# ─────────────────────────────────────────────────────────────
# 4. Complete Training Loop — Classification Example
# ─────────────────────────────────────────────────────────────
print("\n── 4. Complete Training Loop (Classification) ──")

# Synthetic 4-class dataset
N = 800
X = torch.randn(N, 10)
# True labels: class based on which quadrant of first 2 features
y_labels = ((X[:, 0] > 0).long() * 2 + (X[:, 1] > 0).long())  # 0,1,2,3

split = int(0.8 * N)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y_labels[:split], y_labels[split:]

train_loader = DataLoader(
    TensorDataset(X_train, y_train), batch_size=64, shuffle=True
)
test_loader = DataLoader(
    TensorDataset(X_test, y_test), batch_size=64, shuffle=False
)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 4),   # 4 classes, raw logits
        )

    def forward(self, x):
        return self.net(x)


model = Classifier().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()


def accuracy(logits, labels):
    """Compute classification accuracy."""
    preds = logits.argmax(dim=1)  # predicted class index
    return (preds == labels).float().mean().item()


NUM_EPOCHS = 20

for epoch in range(NUM_EPOCHS):
    # Training
    model.train()
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Evaluation
    if (epoch + 1) % 5 == 0:
        model.eval()
        total_acc = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                total_acc += accuracy(logits, y_batch)
        avg_acc = total_acc / len(test_loader)
        print(f"  Epoch {epoch+1:3d}/{NUM_EPOCHS} | Test Accuracy: {avg_acc:.2%}")


# ─────────────────────────────────────────────────────────────
# 5. Learning Rate Scheduling
# ─────────────────────────────────────────────────────────────
print("\n── 5. Learning Rate Scheduling ──")

model = Classifier().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)

# ReduceLROnPlateau — reduce LR when metric stops improving
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)

print("Initial LR:", optimizer.param_groups[0]['lr'])
for epoch in range(10):
    # ... (pretend we compute val_loss here) ...
    fake_val_loss = 1.0 / (epoch + 1)  # decreasing loss
    scheduler.step(fake_val_loss)

print("LR after 10 epochs:", optimizer.param_groups[0]['lr'])

# Warmup + Cosine Decay (common in modern training)
optimizer = optim.AdamW(model.parameters(), lr=1e-3)
cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)
print("Cosine scheduler created (T_max=50 epochs)")


# ─────────────────────────────────────────────────────────────
# 6. Gradient Clipping
# ─────────────────────────────────────────────────────────────
print("\n── 6. Gradient Clipping ──")
# Prevents exploding gradients (especially in RNNs/deep nets)

model = Classifier().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

X_batch = torch.randn(32, 10).to(device)
y_batch = torch.randint(0, 4, (32,)).to(device)

logits = model(X_batch)
loss = loss_fn(logits, y_batch)
optimizer.zero_grad()
loss.backward()

# Clip gradients to max norm of 1.0 BEFORE optimizer.step()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
print("Gradient clipping applied (max_norm=1.0)")


print("\n" + "=" * 60)
print("✓ Training Loop complete! Move on to: 05_data/")
print("=" * 60)
