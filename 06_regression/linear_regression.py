"""
06 - Linear Regression from Scratch
=====================================
Build a complete linear regression model from scratch,
then upgrade step by step to using PyTorch's built-ins.

This is a great "hello world" to understand the full pipeline.

Run: python 06_regression/linear_regression.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

print("=" * 60)
print("Linear Regression — from scratch to full pipeline")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

torch.manual_seed(42)


# ─────────────────────────────────────────────────────────────
# 1. Generate Synthetic Regression Data
# ─────────────────────────────────────────────────────────────
print("── 1. Generating Data ──")
# True relationship: y = 2*x + 1 + noise

N = 200
X = torch.linspace(-3, 3, N).unsqueeze(1)  # shape (N, 1)
y_true = 2 * X + 1
noise = 0.5 * torch.randn(N, 1)
y = y_true + noise

print(f"X shape: {X.shape}, y shape: {y.shape}")
print(f"X range: [{X.min():.1f}, {X.max():.1f}]")
print(f"y range: [{y.min():.2f}, {y.max():.2f}]")


# ─────────────────────────────────────────────────────────────
# 2. Pure PyTorch — Manual Parameters (no nn.Module)
# ─────────────────────────────────────────────────────────────
print("\n── 2. Manual Linear Regression ──")
# y = w * x + b, learn w and b via gradient descent

w = torch.tensor(0.0, requires_grad=True)  # initialize weight
b = torch.tensor(0.0, requires_grad=True)  # initialize bias
lr = 0.1

print(f"Initial: w={w.item():.3f}, b={b.item():.3f}")

for epoch in range(50):
    # Forward pass
    y_pred = w * X + b

    # Loss (MSE)
    loss = ((y_pred - y) ** 2).mean()

    # Backward
    loss.backward()

    # Update (must use no_grad to avoid tracking this op)
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # Zero gradients
    w.grad.zero_()
    b.grad.zero_()

    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}: loss={loss.item():.4f}, "
              f"w={w.item():.3f}, b={b.item():.3f}")

print(f"\nLearned: w={w.item():.3f} (true: 2.0), b={b.item():.3f} (true: 1.0)")


# ─────────────────────────────────────────────────────────────
# 3. Using nn.Linear + MSELoss + SGD
# ─────────────────────────────────────────────────────────────
print("\n── 3. nn.Linear + SGD ──")

model = nn.Linear(1, 1)  # 1 input, 1 output feature
print(f"Initial: w={model.weight.item():.3f}, b={model.bias.item():.3f}")

optimizer = optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

X, y = X.to(device), y.to(device)
model = model.to(device)

for epoch in range(100):
    model.train()
    y_pred = model(X)
    loss = loss_fn(y_pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"  Epoch {epoch+1:3d}: loss={loss.item():.4f}")

w_learned = model.weight.item()
b_learned = model.bias.item()
print(f"\nLearned: w={w_learned:.3f} (true: 2.0), b={b_learned:.3f} (true: 1.0)")


# ─────────────────────────────────────────────────────────────
# 4. Multi-Feature Linear Regression
# ─────────────────────────────────────────────────────────────
print("\n── 4. Multi-Feature Regression ──")
# y = 3*x1 - 2*x2 + 0.5*x3 + 1 + noise
# True weights: [3, -2, 0.5], bias: 1

N = 1000
X_multi = torch.randn(N, 3)
true_w = torch.tensor([3.0, -2.0, 0.5])
true_b = 1.0
y_multi = X_multi @ true_w + true_b + 0.1 * torch.randn(N)
y_multi = y_multi.unsqueeze(1)

# DataLoader
dataset = TensorDataset(X_multi, y_multi)
train_n = int(0.8 * N)
train_set, test_set = torch.utils.data.random_split(dataset, [train_n, N - train_n])
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=64)

model = nn.Linear(3, 1).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.MSELoss()

for epoch in range(50):
    model.train()
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        pred = model(X_b)
        loss = loss_fn(pred, y_b)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    test_loss = sum(loss_fn(model(X_b.to(device)), y_b.to(device)).item()
                    for X_b, y_b in test_loader) / len(test_loader)

print(f"Test MSE: {test_loss:.6f}")
print(f"Learned weights: {model.weight.detach().cpu().squeeze().tolist()}")
print(f"True weights:    {true_w.tolist()}")
print(f"Learned bias: {model.bias.item():.3f} (true: {true_b})")


# ─────────────────────────────────────────────────────────────
# 5. Polynomial Regression — Feature Engineering
# ─────────────────────────────────────────────────────────────
print("\n── 5. Polynomial Regression ──")
# Fit a curve y = 0.5*x^3 - x^2 + 2 using linear regression
# on polynomial features [x, x², x³]

N = 300
X_1d = torch.linspace(-3, 3, N)
y_poly = 0.5 * X_1d**3 - X_1d**2 + 2 + 0.5 * torch.randn(N)

# Polynomial features: [x, x², x³]
X_poly = torch.stack([X_1d, X_1d**2, X_1d**3], dim=1)  # (N, 3)
y_poly = y_poly.unsqueeze(1)  # (N, 1)

poly_model = nn.Linear(3, 1)
poly_optimizer = optim.Adam(poly_model.parameters(), lr=1e-2)

for epoch in range(500):
    pred = poly_model(X_poly)
    loss = nn.MSELoss()(pred, y_poly)
    poly_optimizer.zero_grad()
    loss.backward()
    poly_optimizer.step()

print(f"Polynomial regression final loss: {loss.item():.4f}")
print(f"Learned coefficients: {poly_model.weight.detach().squeeze().tolist()}")
print(f"Expected approx: [0.5, -1.0, 0.0] → [x, x², x³] coeficients mapped from [x³, x², x] ≈ [0.5, -1, 0]")


# ─────────────────────────────────────────────────────────────
# 6. Metrics
# ─────────────────────────────────────────────────────────────
print("\n── 6. Regression Metrics ──")

y_true_v = torch.tensor([3.0, 2.0, 7.0, 5.0])
y_pred_v = torch.tensor([2.8, 2.5, 6.5, 5.2])

# MSE
mse = ((y_pred_v - y_true_v) ** 2).mean()
# MAE
mae = (y_pred_v - y_true_v).abs().mean()
# RMSE
rmse = mse.sqrt()
# R² (coefficient of determination)
ss_res = ((y_true_v - y_pred_v) ** 2).sum()
ss_tot = ((y_true_v - y_true_v.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot

print(f"MSE:  {mse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")  # 1.0 = perfect, 0 = same as predicting mean


print("\n" + "=" * 60)
print("✓ Regression complete! Move on to: 07_classification/")
print("=" * 60)
