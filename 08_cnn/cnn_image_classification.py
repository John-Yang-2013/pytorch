"""
08 - Convolutional Neural Networks (CNN)
==========================================
CNNs are designed for spatial data (images, audio spectrograms).
Key operations:
  - Conv2d: applies learnable filters, detects local patterns
  - MaxPool2d: reduces spatial dimensions, adds translation invariance
  - BatchNorm2d: normalizes activations, stabilizes training

Architecture: (Conv → BN → ReLU → Pool) × N → Flatten → FC layers

Run: python 08_cnn/cnn_image_classification.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("Convolutional Neural Networks (CNN)")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

torch.manual_seed(42)


# ─────────────────────────────────────────────────────────────
# 1. Understanding Conv2d
# ─────────────────────────────────────────────────────────────
print("── 1. Understanding Conv2d ──")

# Conv2d(in_channels, out_channels, kernel_size, stride, padding)
conv = nn.Conv2d(
    in_channels=3,    # RGB image has 3 channels
    out_channels=16,  # number of filters (learned)
    kernel_size=3,    # 3×3 filter
    stride=1,         # step size of filter
    padding=1,        # pad borders to preserve spatial size
)

# Input: (batch, channels, height, width)
x = torch.randn(4, 3, 32, 32)  # batch of 4 RGB 32×32 images
out = conv(x)
print(f"Conv2d: input {x.shape} → output {out.shape}")  # (4, 16, 32, 32)

# With stride=2: halves spatial dimensions
conv_stride = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
out_stride = conv_stride(x)
print(f"Conv2d (stride=2): input {x.shape} → output {out_stride.shape}")  # (4, 16, 16, 16)

# Output size formula:
# H_out = floor((H_in + 2*padding - kernel_size) / stride) + 1
H_in, P, K, S = 32, 1, 3, 1
H_out = (H_in + 2 * P - K) // S + 1
print(f"Output height: ({H_in} + 2×{P} - {K}) / {S} + 1 = {H_out}")

# MaxPool2d: takes max value in each window — reduces size
pool = nn.MaxPool2d(kernel_size=2, stride=2)  # halves spatial dims
out_pool = pool(out)
print(f"MaxPool2d: {out.shape} → {out_pool.shape}")  # (4, 16, 16, 16)

# Learnable parameters of a conv layer
print(f"Conv2d params: kernels={conv.weight.shape}, bias={conv.bias.shape}")
# weight: (out_channels, in_channels, kH, kW) = (16, 3, 3, 3)
total = conv.weight.numel() + conv.bias.numel()
print(f"Total conv params: {total}  (16 filters × 3×3×3 weights + 16 bias)")


# ─────────────────────────────────────────────────────────────
# 2. A Simple CNN
# ─────────────────────────────────────────────────────────────
print("\n── 2. Simple CNN Architecture ──")

class SimpleCNN(nn.Module):
    """
    A simple CNN for 32×32 image classification.
    Architecture:
      Conv(3→32) → BN → ReLU → Pool   → 32×16×16
      Conv(32→64) → BN → ReLU → Pool  → 64×8×8
      Conv(64→128) → BN → ReLU → Pool → 128×4×4
      Flatten → FC(2048→256) → ReLU → Dropout → FC(256→num_classes)
    """

    def __init__(self, num_classes=10):
        super().__init__()

        # Feature extractor (convolutional backbone)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 32×32×3 → 32×32×32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                          # 32×32 → 16×16

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 16×16×32 → 16×16×64
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                          # 16×16 → 8×8

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # 8×8×64 → 8×8×128
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                          # 8×8 → 4×4
        )

        # Classifier (fully connected head)
        self.classifier = nn.Sequential(
            nn.Flatten(),                                # 128×4×4 = 2048
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = SimpleCNN(num_classes=10)
print(model)

# Test forward pass
x = torch.randn(4, 3, 32, 32)
out = model(x)
print(f"\nForward pass: {x.shape} → {out.shape}")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")


# ─────────────────────────────────────────────────────────────
# 3. Training on Synthetic Image Data
# ─────────────────────────────────────────────────────────────
print("\n── 3. Training CNN on Synthetic Images ──")
# Real CIFAR-10 needs download; we use random data to demonstrate training

N_train, N_test = 512, 128
num_classes = 10

X_train = torch.randn(N_train, 3, 32, 32)
y_train = torch.randint(0, num_classes, (N_train,))
X_test = torch.randn(N_test, 3, 32, 32)
y_test = torch.randint(0, num_classes, (N_test,))

train_loader = DataLoader(TensorDataset(X_train, y_train),
                          batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test),
                         batch_size=32, shuffle=False)

model = SimpleCNN(num_classes=num_classes).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
loss_fn = nn.CrossEntropyLoss()


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            preds = model(X_b).argmax(dim=1)
            correct += (preds == y_b).sum().item()
            total += y_b.size(0)
    return correct / total


print("Training (on random data — to verify pipeline works):")
for epoch in range(8):
    model.train()
    epoch_loss = 0.0
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        logits = model(X_b)
        loss = loss_fn(logits, y_b)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    scheduler.step()
    avg_loss = epoch_loss / len(train_loader)
    train_acc = evaluate(model, train_loader, device)
    print(f"  Epoch {epoch+1}/8 | Loss: {avg_loss:.3f} | "
          f"Train Acc: {train_acc:.2%} | "
          f"LR: {scheduler.get_last_lr()[0]:.5f}")

print("(With real CIFAR-10 data, a deeper model achieves 90%+ after ~50 epochs)")


# ─────────────────────────────────────────────────────────────
# 4. Using Real CIFAR-10 (optional — requires download)
# ─────────────────────────────────────────────────────────────
print("\n── 4. Real CIFAR-10 (commented — enable to download) ──")
print("""
To train on real CIFAR-10, uncomment this block:

    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_data = datasets.CIFAR10('./data', train=True,
                                   download=True, transform=transform)
    test_data = datasets.CIFAR10('./data', train=False,
                                  download=True, transform=transforms.Compose([
                                      transforms.ToTensor(),
                                      transforms.Normalize(...)
                                  ]))

    train_loader = DataLoader(train_data, batch_size=128, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_data, batch_size=128, num_workers=4)

    classes = ['plane', 'car', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
""")


# ─────────────────────────────────────────────────────────────
# 5. ModernCNN — Residual Block
# ─────────────────────────────────────────────────────────────
print("── 5. Residual Block (ResNet building block) ──")


class ResidualBlock(nn.Module):
    """
    ResNet residual block: output = F(x) + x
    The skip connection x allows gradients to flow directly backwards,
    enabling very deep networks (50-152+ layers).
    """

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x                          # skip connection
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)          # add skip connection
        return out


block = ResidualBlock(64)
x = torch.randn(2, 64, 16, 16)
out = block(x)
print(f"ResidualBlock: {x.shape} → {out.shape}")  # same shape
print(f"ResBlock params: {sum(p.numel() for p in block.parameters()):,}")


# ─────────────────────────────────────────────────────────────
# 6. Using Pretrained CNN from torchvision (see also 10_transfer_learning)
# ─────────────────────────────────────────────────────────────
print("\n── 6. Pretrained Models (quick reference) ──")
print("""
Available in torchvision.models:
  ResNet family:  resnet18, resnet34, resnet50, resnet101, resnet152
  EfficientNet:   efficientnet_b0 ... efficientnet_b7
  VGG:            vgg11, vgg13, vgg16, vgg19
  MobileNet:      mobilenet_v2, mobilenet_v3_small, mobilenet_v3_large
  ViT:            vit_b_16, vit_b_32, vit_l_16 (Vision Transformers)
  ConvNeXt:       convnext_tiny, convnext_small, convnext_base

Quick load:
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.eval()  # for inference

See 10_transfer_learning/pretrained_models.py for fine-tuning guide.
""")


print("\n" + "=" * 60)
print("✓ CNN complete! Move on to: 09_rnn_lstm/")
print("=" * 60)
