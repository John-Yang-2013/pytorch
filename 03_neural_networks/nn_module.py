"""
03 - Neural Networks with nn.Module
=====================================
torch.nn is PyTorch's neural network library. The central class is
nn.Module — every model, layer, and block inherits from it.

Key responsibilities of nn.Module:
  - Registers parameters (learnable weights)
  - Manages train/eval state
  - Enables state_dict save/load
  - Handles device movement (.to(device))

Run: python 03_neural_networks/nn_module.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 60)
print("Neural Networks — nn.Module")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")


# ─────────────────────────────────────────────────────────────
# 1. Built-in Layers
# ─────────────────────────────────────────────────────────────
print("── 1. Common Built-in Layers ──")

# Linear layer: y = xW^T + b  (fully-connected / dense)
linear = nn.Linear(in_features=4, out_features=3)
print("Linear:", linear)
print("  weight shape:", linear.weight.shape)  # (out, in) = (3, 4)
print("  bias shape:", linear.bias.shape)       # (out,)   = (3,)

x = torch.randn(10, 4)   # batch of 10 samples, 4 features each
out = linear(x)
print("  input:", x.shape, "→ output:", out.shape)  # (10, 3)

# Activation functions
relu = nn.ReLU()           # max(0, x) — most common
sigmoid = nn.Sigmoid()     # 1/(1+e^-x) — binary output
tanh = nn.Tanh()           # (e^x - e^-x)/(e^x + e^-x)
softmax = nn.Softmax(dim=1)  # multi-class probabilities (sum=1)
leaky_relu = nn.LeakyReLU(0.01)  # allows small negative values
gelu = nn.GELU()           # used in transformers

x_test = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print("\nActivation functions on", x_test.tolist(), ":")
print("  ReLU:    ", relu(x_test).tolist())
print("  Sigmoid: ", [f"{v:.3f}" for v in sigmoid(x_test).tolist()])
print("  Tanh:    ", [f"{v:.3f}" for v in tanh(x_test).tolist()])

# Dropout — randomly zeros elements during training (regularization)
dropout = nn.Dropout(p=0.5)  # 50% probability of zeroing

# BatchNorm — normalizes activations across the batch
bn = nn.BatchNorm1d(num_features=4)

# Convolution layers
conv2d = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
# input: (N, 3, H, W), output: (N, 16, H, W) with padding=1

# Pooling
maxpool = nn.MaxPool2d(kernel_size=2, stride=2)  # halves spatial dims
avgpool = nn.AdaptiveAvgPool2d((1, 1))            # global average pooling


# ─────────────────────────────────────────────────────────────
# 2. nn.Sequential — quick model building
# ─────────────────────────────────────────────────────────────
print("\n── 2. nn.Sequential ──")

# Sequential stacks layers in order, output of one feeds next
model = nn.Sequential(
    nn.Linear(784, 256),   # input: flattened 28x28 image
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 10),    # output: 10 class logits
)
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params: {total_params:,}")
print(f"Trainable params: {trainable_params:,}")

# Forward pass
x = torch.randn(32, 784)   # batch of 32 images
out = model(x)
print(f"Input: {x.shape} → Output: {out.shape}")  # (32, 10)


# ─────────────────────────────────────────────────────────────
# 3. Custom nn.Module — the recommended approach
# ─────────────────────────────────────────────────────────────
print("\n── 3. Custom nn.Module ──")

class MLP(nn.Module):
    """Multi-Layer Perceptron — a simple fully-connected network."""

    def __init__(self, input_size, hidden_size, output_size, dropout=0.2):
        super().__init__()  # ALWAYS call super().__init__()

        # Define layers as attributes — they auto-register as submodules
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Define the forward pass. PyTorch calls this when you do model(x)."""
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)   # NO activation — raw logits for CrossEntropyLoss
        return x


model = MLP(input_size=20, hidden_size=64, output_size=5)
print(model)

x = torch.randn(8, 20)   # batch_size=8, input_features=20
out = model(x)
print(f"Output shape: {out.shape}")  # (8, 5)


# ─────────────────────────────────────────────────────────────
# 4. Nested Modules — building complex architectures
# ─────────────────────────────────────────────────────────────
print("\n── 4. Nested Modules ──")

class Block(nn.Module):
    """A reusable building block used inside a bigger model."""

    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(size, size),
            nn.LayerNorm(size),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.net(x)  # residual / skip connection


class DeepNet(nn.Module):
    """A deeper network using repeated Block modules."""

    def __init__(self, input_size, hidden_size, output_size, num_blocks=3):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)
        # nn.ModuleList — holds modules in a list (all registered)
        self.blocks = nn.ModuleList([Block(hidden_size) for _ in range(num_blocks)])
        self.output_proj = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)           # each block has residual connection
        return self.output_proj(x)


deep_model = DeepNet(input_size=16, hidden_size=32, output_size=4, num_blocks=3)
x = torch.randn(4, 16)
out = deep_model(x)
print(f"DeepNet output: {out.shape}")


# ─────────────────────────────────────────────────────────────
# 5. Model State — train vs eval mode
# ─────────────────────────────────────────────────────────────
print("\n── 5. Training vs Eval Mode ──")

model = MLP(20, 64, 5)

# Training mode (default): Dropout is ACTIVE, BatchNorm uses batch stats
model.train()
print("Training mode:", model.training)  # True

# Eval mode: Dropout is DISABLED, BatchNorm uses running stats
model.eval()
print("Eval mode:", model.training)  # False

# ALWAYS remember to switch back to train() after evaluation!
model.train()


# ─────────────────────────────────────────────────────────────
# 6. Device placement
# ─────────────────────────────────────────────────────────────
print("\n── 6. Device Placement ──")

model = MLP(20, 64, 5)
model = model.to(device)  # moves ALL parameters and buffers to device

x = torch.randn(8, 20).to(device)  # input must be on same device!
out = model(x)
print(f"Model on: {device}, input on: {x.device}, output on: {out.device}")


# ─────────────────────────────────────────────────────────────
# 7. torch.nn.functional — functional API
# ─────────────────────────────────────────────────────────────
print("\n── 7. torch.nn.functional ──")
# F contains stateless versions of all layers
# Useful when you need fine-grained control inside forward()

x = torch.randn(4, 10)
print("F.relu:", F.relu(x).shape)
print("F.softmax:", F.softmax(x, dim=1).shape)
print("F.dropout (training):", F.dropout(x, p=0.5, training=True).shape)

# Loss functions from F
logits = torch.randn(8, 5)     # batch of 8, 5 classes
labels = torch.randint(0, 5, (8,))  # true class indices

loss = F.cross_entropy(logits, labels)  # combines LogSoftmax + NLLLoss
print(f"Cross-entropy loss: {loss.item():.4f}")

# Binary cross entropy
pred = torch.sigmoid(torch.randn(8))
target = torch.zeros(8)
bce_loss = F.binary_cross_entropy(pred, target)
print(f"BCE loss: {bce_loss.item():.4f}")


# ─────────────────────────────────────────────────────────────
# 8. Inspecting a model
# ─────────────────────────────────────────────────────────────
print("\n── 8. Inspecting a Model ──")

model = MLP(20, 64, 5)

# Named parameters
print("Named parameters:")
for name, param in model.named_parameters():
    print(f"  {name}: {param.shape}")

# Named children (immediate submodules)
print("\nNamed children:")
for name, module in model.named_children():
    print(f"  {name}: {type(module).__name__}")

# state_dict — all parameters as an OrderedDict
state = model.state_dict()
print("\nState dict keys:", list(state.keys()))


print("\n" + "=" * 60)
print("✓ nn.Module complete! Move on to: 04_training/")
print("=" * 60)
