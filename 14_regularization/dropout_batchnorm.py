"""
14 - Regularization Techniques
================================
Regularization prevents overfitting — where your model memorizes
training data but fails to generalize to new examples.

Techniques covered:
  - Dropout
  - BatchNorm / LayerNorm
  - Weight Decay (L2 regularization)
  - Data Augmentation
  - Early Stopping (see 11_save_load)

Run: python 14_regularization/dropout_batchnorm.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("Regularization — Dropout, BatchNorm, Weight Decay")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

torch.manual_seed(42)


# ─────────────────────────────────────────────────────────────
# 1. Dropout
# ─────────────────────────────────────────────────────────────
print("── 1. Dropout ──")

dropout = nn.Dropout(p=0.5)  # 50% of neurons randomly zeroed during training

x = torch.ones(1, 10)
print(f"Input: {x}")

# Training mode: dropout is active
dropout.train()
print(f"Train (dropout active): {dropout(x)}")  # ~half are 0

# Eval mode: dropout is DISABLED (all neurons active)
dropout.eval()
print(f"Eval  (dropout off):    {dropout(x)}")  # all ones

# Note: PyTorch scales values during training to maintain expected sum
# (inverted dropout), so no adjustment needed at eval time

# Dropout2d — drops entire feature maps (spatial dropout, good for CNNs)
dropout2d = nn.Dropout2d(p=0.3)
x_2d = torch.ones(2, 4, 8, 8)   # (batch, channels, H, W)
dropout2d.train()
out = dropout2d(x_2d)
# Entire channels are zeroed, not individual pixels
channels_zero = (out.sum(dim=[2,3]) == 0).sum().item()
print(f"\nDropout2d: {channels_zero}/{2*4} channel maps dropped")


# ─────────────────────────────────────────────────────────────
# 2. Batch Normalization
# ─────────────────────────────────────────────────────────────
print("\n── 2. Batch Normalization ──")

# BatchNorm1d — for fully-connected layers / sequences
bn1d = nn.BatchNorm1d(num_features=4)  # 4 features

x = torch.tensor([
    [2.0, 4.0, 1.0, 10.0],   # sample 1
    [4.0, 8.0, 3.0, 20.0],   # sample 2
    [6.0, 12.0, 5.0, 30.0],  # sample 3
])

bn1d.train()
out = bn1d(x)
print("BatchNorm1d output (should be ~zero mean, unit var per feature):")
print(f"  mean per feature: {out.mean(dim=0).tolist()}")
print(f"  std  per feature: {out.std(dim=0).tolist()}")
print(f"  gamma (learnable): {bn1d.weight.data.tolist()}")
print(f"  beta  (learnable): {bn1d.bias.data.tolist()}")

# BatchNorm2d — for convolutional layers
bn2d = nn.BatchNorm2d(num_features=16)   # 16 channels
x_conv = torch.randn(8, 16, 32, 32)     # (batch, channels, H, W)
out_conv = bn2d(x_conv)
print(f"\nBatchNorm2d: {x_conv.shape} → {out_conv.shape}")

# Running statistics: updated during training, used fixed at eval
bn1d.eval()  # switches to using running_mean and running_var
bn1d.train() # switches back to batch statistics


# ─────────────────────────────────────────────────────────────
# 3. Layer Normalization
# ─────────────────────────────────────────────────────────────
print("\n── 3. Layer Normalization ──")
# LayerNorm normalizes ACROSS features for each sample
# (vs BatchNorm which normalizes across batch)
# Works with batch_size=1, essential for Transformers

ln = nn.LayerNorm(normalized_shape=10)  # last dimension

x = torch.randn(4, 10)   # batch of 4, 10 features
out = ln(x)

print(f"LayerNorm: {x.shape} → {out.shape}")
print(f"  Per-sample mean: {out.mean(dim=1).tolist()}")  # ≈ 0 for each sample
print(f"  Per-sample std:  {[f'{v:.3f}' for v in out.std(dim=1).tolist()]}")  # ≈ 1

# LayerNorm for sequences (used in Transformers)
ln_seq = nn.LayerNorm(normalized_shape=64)  # 64 = embedding dim
x_seq = torch.randn(8, 50, 64)              # (batch, seq_len, embed_dim)
out_seq = ln_seq(x_seq)
print(f"LayerNorm (sequence): {x_seq.shape} → {out_seq.shape}")

# When to use which:
print("""
BatchNorm vs LayerNorm:
  BatchNorm: normalizes across BATCH per feature → requires large batch
    - Best for: CNNs, fully-connected
    - Breaks with batch_size=1
  LayerNorm: normalizes across FEATURES per sample → batch-size independent
    - Best for: Transformers, RNNs, small batches
    - Required for: language models
""")


# ─────────────────────────────────────────────────────────────
# 4. Weight Decay (L2 Regularization)
# ─────────────────────────────────────────────────────────────
print("── 4. Weight Decay (L2 Regularization) ──")
# Adds penalty term: loss_total = loss + lambda * sum(weights²)
# Shrinks weights towards zero, reduces model complexity
# In PyTorch: built into optimizers via weight_decay parameter

model = nn.Linear(10, 5)

# SGD with L2 (weight_decay = lambda)
optimizer_l2 = optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4)

# Adam with weight decay (proper decoupled form = AdamW)
# WARNING: Adam's weight_decay is NOT L2 due to adaptive learning rates
# Use AdamW for proper weight decay with Adam
optimizer_adamw = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

print("Weight decay (L2) added to SGD optimizer:  weight_decay=1e-4")
print("Weight decay via AdamW (recommended):       weight_decay=0.01")

# Selective weight decay (typical: skip biases and LayerNorm params)
def get_param_groups(model, weight_decay):
    """Exclude bias and normalization params from weight decay."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if 'bias' in name or 'norm' in name or 'bn' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ]

param_groups = get_param_groups(model, weight_decay=1e-4)
optimizer_selective = optim.AdamW(param_groups, lr=1e-3)
print("Selective weight decay (biases excluded) configured")


# ─────────────────────────────────────────────────────────────
# 5. Overfitting Demo — with and without regularization
# ─────────────────────────────────────────────────────────────
print("\n── 5. Overfitting Demo ──")
# Small dataset + complex model = overfit (high train acc, low test acc)
# Adding Dropout + weight_decay = better generalization

N = 200
X = torch.randn(N, 20)
y = (X[:, :5].sum(1) > 0).long()   # only first 5 features matter

X_train, X_test = X[:160].to(device), X[160:].to(device)
y_train, y_test = y[:160].to(device), y[160:].to(device)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

def make_model(use_dropout, use_bn):
    """Build model with optional regularization."""
    layers = [nn.Linear(20, 128)]
    if use_bn:
        layers.append(nn.BatchNorm1d(128))
    layers.append(nn.ReLU())
    if use_dropout:
        layers.append(nn.Dropout(0.5))
    layers.extend([nn.Linear(128, 64)])
    if use_bn:
        layers.append(nn.BatchNorm1d(64))
    layers.append(nn.ReLU())
    if use_dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.Linear(64, 2))
    return nn.Sequential(*layers).to(device)


def train_and_eval(model, use_wd, epochs=30):
    wd = 1e-3 if use_wd else 0.0
    opt = optim.Adam(model.parameters(), lr=5e-3, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for X_b, y_b in train_loader:
            logits = model(X_b)
            loss = loss_fn(logits, y_b)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        train_acc = (model(X_train).argmax(1) == y_train).float().mean().item()
        test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()
    return train_acc, test_acc


print("Training 3 models (30 epochs each)...")

# No regularization
m1 = make_model(use_dropout=False, use_bn=False)
tr1, te1 = train_and_eval(m1, use_wd=False)
print(f"  No regularization:     train={tr1:.2%}, test={te1:.2%}")

# Only weight decay
m2 = make_model(use_dropout=False, use_bn=False)
tr2, te2 = train_and_eval(m2, use_wd=True)
print(f"  Weight decay only:     train={tr2:.2%}, test={te2:.2%}")

# Full regularization: Dropout + BatchNorm + weight decay
m3 = make_model(use_dropout=True, use_bn=True)
tr3, te3 = train_and_eval(m3, use_wd=True)
print(f"  Full regularization:   train={tr3:.2%}, test={te3:.2%}")


# ─────────────────────────────────────────────────────────────
# 6. Gradient Norms — monitoring training health
# ─────────────────────────────────────────────────────────────
print("\n── 6. Monitoring Gradient Norms ──")

model = make_model(use_dropout=True, use_bn=True)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# One training step
model.train()
X_b, y_b = next(iter(train_loader))
logits = model(X_b)
loss = loss_fn(logits, y_b)
optimizer.zero_grad()
loss.backward()

# Check gradient norms per layer
print("Gradient norms per layer:")
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        print(f"  {name}: {grad_norm:.4f}")

# Global gradient norm
total_norm = sum(p.grad.norm() ** 2 for p in model.parameters()
                 if p.grad is not None) ** 0.5
print(f"Total gradient norm: {total_norm.item():.4f}")

# Clip and update
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
print("Gradients clipped to max_norm=1.0, weights updated")


print("\n" + "=" * 60)
print("✓ Regularization complete!")
print("\nAll example files completed! You've covered:")
print("  Tensors → Autograd → Neural Networks → Training Loop")
print("  → Data Loading → Regression → Classification")
print("  → CNN → RNN/LSTM → Transfer Learning → Save/Load")
print("  → Apple M4 MPS → Custom Components → Regularization")
print("=" * 60)
