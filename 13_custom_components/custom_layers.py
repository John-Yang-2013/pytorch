"""
13 - Custom Components: Layers, Loss Functions, Activations
============================================================
When built-ins aren't enough, you can write custom:
  - Loss functions
  - Activation functions
  - Layers with learnable parameters
  - Hooks for activation inspection

Run: python 13_custom_components/custom_layers.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 60)
print("Custom Components — Layers, Losses, Activations, Hooks")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")


# ─────────────────────────────────────────────────────────────
# 1. Custom Loss Functions
# ─────────────────────────────────────────────────────────────
print("── 1. Custom Loss Functions ──")

class FocalLoss(nn.Module):
    """
    Focal Loss — for imbalanced classification.
    Reduces loss for well-classified examples,
    focuses training on hard / misclassified samples.
    From paper: "Focal Loss for Dense Object Detection" (Lin et al., 2017)

    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # logits: (batch, num_classes), targets: (batch,)
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # probability of correct class
        focal = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal.mean()
        elif self.reduction == 'sum':
            return focal.sum()
        return focal


class HuberLoss(nn.Module):
    """
    Huber Loss (Smooth L1) — regression loss that's less sensitive to outliers.
    L1 for large errors (robust), MSE for small errors (smooth gradient).
    """

    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta

    def forward(self, pred, target):
        diff = (pred - target).abs()
        # Quadratic for small errors, linear for large
        loss = torch.where(
            diff < self.delta,
            0.5 * diff ** 2,                                  # MSE region
            self.delta * (diff - 0.5 * self.delta),           # L1 region
        )
        return loss.mean()


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss — for metric learning / similarity tasks.
    Pushes similar pairs together, dissimilar pairs apart.
    """

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        # label: 1 = similar pair, 0 = dissimilar pair
        dist = F.pairwise_distance(output1, output2)
        similar_loss = label * dist ** 2
        dissimilar_loss = (1 - label) * F.relu(self.margin - dist) ** 2
        return (similar_loss + dissimilar_loss).mean()


# Test custom losses
logits = torch.randn(8, 4)
targets = torch.randint(0, 4, (8,))

focal = FocalLoss(alpha=1.0, gamma=2.0)
huber = HuberLoss(delta=1.0)

fl = focal(logits, targets)
print(f"Focal Loss: {fl.item():.4f}")

pred = torch.randn(8, 1)
tgt = torch.randn(8, 1)
hl = huber(pred, tgt)
print(f"Huber Loss: {hl.item():.4f}")


# ─────────────────────────────────────────────────────────────
# 2. Custom Activation Functions
# ─────────────────────────────────────────────────────────────
print("\n── 2. Custom Activation Functions ──")

class Swish(nn.Module):
    """Swish activation: x * sigmoid(x). Used in EfficientNet."""
    def forward(self, x):
        return x * torch.sigmoid(x)


class Mish(nn.Module):
    """Mish: x * tanh(softplus(x)). Slightly better than ReLU on some tasks."""
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class PReLU_Custom(nn.Module):
    """Parametric ReLU: learn the slope for negative values."""
    def __init__(self, num_features=1):
        super().__init__()
        # Learnable parameter!
        self.alpha = nn.Parameter(torch.ones(num_features) * 0.25)

    def forward(self, x):
        return torch.where(x >= 0, x, self.alpha * x)


x = torch.linspace(-3, 3, 7)
print(f"Input:  {x.tolist()}")
print(f"Swish:  {[f'{v:.3f}' for v in Swish()(x).tolist()]}")
print(f"Mish:   {[f'{v:.3f}' for v in Mish()(x).tolist()]}")

prelu = PReLU_Custom()
print(f"PReLU:  {[f'{v:.3f}' for v in prelu(x).tolist()]}")
print(f"PReLU alpha (learnable): {prelu.alpha.data.tolist()}")


# ─────────────────────────────────────────────────────────────
# 3. Custom Layers with Learnable Parameters
# ─────────────────────────────────────────────────────────────
print("\n── 3. Custom Layers ──")

class LinearWithBias(nn.Module):
    """Custom linear layer — educational reimplementation of nn.Linear."""

    def __init__(self, in_features, out_features):
        super().__init__()
        # nn.Parameter registers tensor as a learnable parameter
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        # Initialize with Kaiming uniform (same as nn.Linear)
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class LayerNorm(nn.Module):
    """
    Layer Normalization — normalizes per sample across features.
    (Different from BatchNorm which normalizes per feature across batch)
    Used extensively in Transformers.
    """

    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(normalized_shape))   # scale
        self.beta = nn.Parameter(torch.zeros(normalized_shape))   # shift
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention — the core of Transformers.
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    """

    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V, mask=None):
        d_k = Q.size(-1)
        # Attention scores: (batch, heads, seq, seq)
        scores = Q @ K.transpose(-2, -1) / (d_k ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ V, attn_weights


# Test custom layers
layer = LinearWithBias(10, 5)
x = torch.randn(4, 10)
out = layer(x)
print(f"Custom Linear: {x.shape} → {out.shape}")
print(f"  weight: {layer.weight.shape}, bias: {layer.bias.shape}")

ln = LayerNorm(10)
out_ln = ln(x)
print(f"Custom LayerNorm: {x.shape} → {out_ln.shape}")

attn = ScaledDotProductAttention()
Q = K = V = torch.randn(2, 4, 10, 16)  # (batch, heads, seq, dim)
out_attn, weights = attn(Q, K, V)
print(f"Attention: Q{Q.shape} → out{out_attn.shape}, weights{weights.shape}")


# ─────────────────────────────────────────────────────────────
# 4. Weight Initialization
# ─────────────────────────────────────────────────────────────
print("\n── 4. Weight Initialization ──")

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 32)
        self.fc2 = nn.Linear(32, 10)
        self.conv = nn.Conv2d(3, 16, 3)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Kaiming (He) initialization — good for ReLU
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                # Kaiming for conv layers too
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)   # gamma
                nn.init.zeros_(m.bias)    # beta

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


net = Net()
print("Initialized model with Kaiming weights")
print(f"FC1 weight stats: mean={net.fc1.weight.mean():.4f}, "
      f"std={net.fc1.weight.std():.4f}")

# Available initializers:
# nn.init.xavier_uniform_(w)   — for tanh/sigmoid activations
# nn.init.xavier_normal_(w)    — similar, normal distribution
# nn.init.kaiming_uniform_(w)  — for ReLU activations
# nn.init.kaiming_normal_(w)   — similar, normal distribution
# nn.init.orthogonal_(w)       — for RNNs
# nn.init.zeros_(b)            — for biases
# nn.init.normal_(w, 0, 0.01)  — manual normal


# ─────────────────────────────────────────────────────────────
# 5. Hooks — inspect activations without modifying model
# ─────────────────────────────────────────────────────────────
print("\n── 5. Forward Hooks (Activation Inspection) ──")

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 10)
        self.fc2 = nn.Linear(10, 3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


model = SimpleNet()
activations = {}

def hook_fn(name):
    def hook(module, input, output):
        activations[name] = output.detach()
    return hook

# Register hooks
h1 = model.fc1.register_forward_hook(hook_fn('fc1'))
h2 = model.fc2.register_forward_hook(hook_fn('fc2'))

x = torch.randn(4, 5)
out = model(x)

print("Captured activations:")
for name, act in activations.items():
    print(f"  {name}: shape={act.shape}, "
          f"mean={act.mean():.3f}, std={act.std():.3f}")

# Always remove hooks when done (they can slow things down)
h1.remove()
h2.remove()
print("Hooks removed")

# Gradient hooks — inspect gradients during backward
def grad_hook(module, grad_input, grad_output):
    print(f"  Gradient norm at fc1: {grad_output[0].norm():.4f}")

h_grad = model.fc1.register_full_backward_hook(grad_hook)
loss = out.mean()
print("Backward pass gradient info:")
loss.backward()
h_grad.remove()


# ─────────────────────────────────────────────────────────────
# 6. torch.autograd.Function — custom backward pass
# ─────────────────────────────────────────────────────────────
print("\n── 6. Custom autograd.Function ──")

class ClampedReLU(torch.autograd.Function):
    """
    ReLU with clamped gradient — gradient = 1 only in [0, theta].
    (Demonstrates how to write a custom backward pass)
    """

    @staticmethod
    def forward(ctx, x, theta=6.0):
        ctx.save_for_backward(x)
        ctx.theta = theta
        return x.clamp(min=0, max=theta)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        theta = ctx.theta
        # Gradient is 1 where 0 < x < theta, else 0
        grad_input = grad_output * ((x > 0) & (x < theta)).float()
        return grad_input, None  # None for theta (not differentiable)


clamped_relu = ClampedReLU.apply
x = torch.tensor([-1.0, 0.5, 3.0, 7.0], requires_grad=True)
out = clamped_relu(x, 6.0)
print(f"ClampedReLU input:  {x.tolist()}")
print(f"ClampedReLU output: {out.tolist()}")
out.sum().backward()
print(f"Gradient:           {x.grad.tolist()}")
# gradient is 1 for 0.5 and 3.0, 0 for -1 and 7


print("\n" + "=" * 60)
print("✓ Custom Components complete! Move on to: 14_regularization/")
print("=" * 60)
