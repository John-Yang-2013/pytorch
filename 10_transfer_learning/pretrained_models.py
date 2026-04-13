"""
10 - Transfer Learning with Pretrained Models
=============================================
Transfer learning: take a model trained on a large dataset,
adapt it to your specific task. This is the #1 technique in
practical deep learning — almost always beats training from scratch.

Two strategies:
  1. Feature extraction: freeze backbone, train only classifier head
  2. Fine-tuning: unfreeze some/all backbone layers, train everything

Run: python 10_transfer_learning/pretrained_models.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("Transfer Learning — Pretrained Models")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

torch.manual_seed(42)


# ─────────────────────────────────────────────────────────────
# 1. Load a Pretrained Model
# ─────────────────────────────────────────────────────────────
print("── 1. Loading Pretrained ResNet-18 ──")

try:
    from torchvision.models import resnet18, ResNet18_Weights

    # Load with pretrained ImageNet weights (downloads ~45MB the first time)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    print("ResNet-18 architecture:")
    print(model)

    # Inspect the final classifier layer
    print(f"\nOriginal final layer: {model.fc}")
    # Linear(512, 1000) — 1000 ImageNet classes

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

except ImportError:
    print("torchvision not available. Install: pip install torchvision")
    print("Creating a custom model to demonstrate the concepts instead...\n")

    class FakeResNet(nn.Module):
        """Simulates a pretrained backbone for demo purposes."""
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.fc = nn.Linear(64, 1000)

        def forward(self, x):
            x = self.backbone(x).flatten(1)
            return self.fc(x)

    model = FakeResNet()


# ─────────────────────────────────────────────────────────────
# 2. Strategy 1: Feature Extraction (Frozen Backbone)
# ─────────────────────────────────────────────────────────────
print("\n── 2. Feature Extraction — Freeze Backbone ──")

NUM_CLASSES_TASK = 5  # your custom task has 5 classes

# Step 1: Freeze ALL parameters
for param in model.parameters():
    param.requires_grad = False

print("✓ All backbone parameters frozen")

# Step 2: Replace the classifier head with your task's output
# ResNet-18 uses model.fc as the final layer
if hasattr(model, 'fc'):
    in_features = model.fc.in_features if hasattr(model.fc, 'in_features') else 512
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES_TASK),
    )
elif hasattr(model, 'classifier'):  # VGG, EfficientNet style
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES_TASK)

print(f"✓ Classifier replaced: output now {NUM_CLASSES_TASK} classes")

# Verify what's trainable
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"  Trainable: {trainable:,} / {total:,} ({trainable/total:.1%})")

# Only the new head parameters need an optimizer
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)
print(f"  Optimizer will update {trainable:,} parameters only")


# ─────────────────────────────────────────────────────────────
# 3. Strategy 2: Fine-tuning (Unfreeze backbone layers)
# ─────────────────────────────────────────────────────────────
print("\n── 3. Fine-tuning — Unfreeze Layers Selectively ──")

# Reload fresh model
try:
    model_ft = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
except:
    model_ft = FakeResNet()

# Freeze everything first
for param in model_ft.parameters():
    param.requires_grad = False

# Unfreeze last 2 layers (layer4 + fc in ResNet)
# In fine-tuning: typically unfreeze later layers, keep early layers frozen
if hasattr(model_ft, 'layer4'):
    for param in model_ft.layer4.parameters():
        param.requires_grad = True
    print("✓ Unfreeze: layer4")

# Replace classifier
if hasattr(model_ft, 'fc'):
    in_features = model_ft.fc.in_features if hasattr(model_ft.fc, 'in_features') else 512
    model_ft.fc = nn.Linear(in_features, NUM_CLASSES_TASK)
    print(f"✓ Replaced fc: → {NUM_CLASSES_TASK} classes")

# Use different learning rates: small LR for backbone, large for head
try:
    optimizer_ft = optim.Adam([
        {'params': model_ft.layer4.parameters(), 'lr': 1e-4},  # slow: backbone
        {'params': model_ft.fc.parameters(), 'lr': 1e-3},       # fast:  head
    ])
    print("✓ Differential learning rates: backbone=1e-4, head=1e-3")
except AttributeError:
    optimizer_ft = optim.Adam(
        filter(lambda p: p.requires_grad, model_ft.parameters()), lr=1e-3
    )

trainable_ft = sum(p.numel() for p in model_ft.parameters() if p.requires_grad)
total_ft = sum(p.numel() for p in model_ft.parameters())
print(f"Trainable: {trainable_ft:,} / {total_ft:,} ({trainable_ft/total_ft:.1%})")


# ─────────────────────────────────────────────────────────────
# 4. Full Training Pipeline (on synthetic data)
# ─────────────────────────────────────────────────────────────
print("\n── 4. Training the Transfer Learning Model ──")

# Synthetic images (real use: torchvision datasets + transforms)
N_train, N_test = 256, 64
X_train = torch.randn(N_train, 3, 224, 224)  # ImageNet input size
y_train = torch.randint(0, NUM_CLASSES_TASK, (N_train,))
X_test = torch.randn(N_test, 3, 224, 224)
y_test = torch.randint(0, NUM_CLASSES_TASK, (N_test,))

train_loader = DataLoader(TensorDataset(X_train, y_train),
                          batch_size=16, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test),
                         batch_size=16)

# Use the feature extraction model (much faster to train)
model = model.to(device)
loss_fn = nn.CrossEntropyLoss()

print("Training (feature extraction — only head parameters update):")
for epoch in range(5):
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

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            preds = model(X_b).argmax(1)
            correct += (preds == y_b).sum().item()
            total += y_b.size(0)

    print(f"  Epoch {epoch+1}/5 | Loss: {epoch_loss/len(train_loader):.3f} | "
          f"Test Acc: {correct/total:.2%}")

print("(With real images, feature extraction typically gets 80-95% out of the box)")


# ─────────────────────────────────────────────────────────────
# 5. Popular Pretrained Models Reference
# ─────────────────────────────────────────────────────────────
print("\n── 5. Pretrained Models Reference ──")
print("""
torchvision.models — Image classification (ImageNet):
┌─────────────────┬────────────┬──────────┬─────────────┐
│ Model           │ Parameters │ Top-1 Acc│ Speed       │
├─────────────────┼────────────┼──────────┼─────────────┤
│ resnet18        │  11M       │  69.8%   │ Very fast   │
│ resnet50        │  25M       │  76.1%   │ Fast        │
│ efficientnet_b0 │   5M       │  77.7%   │ Fast        │
│ efficientnet_b4 │  19M       │  83.4%   │ Medium      │
│ vit_b_16        │  86M       │  81.1%   │ Medium      │
│ convnext_tiny   │  28M       │  82.1%   │ Fast        │
└─────────────────┴────────────┴──────────┴─────────────┘

HuggingFace Transformers — NLP, multimodal:
  BERT:         bert-base-uncased, bert-large-uncased
  GPT-2:        gpt2, gpt2-medium, gpt2-large
  RoBERTa:      roberta-base, roberta-large
  CLIP:         openai/clip-vit-base-patch32 (image-text)
  LLaMA:        meta-llama/Llama-3-8B (needs access)

Apple M4 (32GB) can run:
  ✓ ResNet-50, EfficientNet: easily
  ✓ ViT-Base/Large: comfortably
  ✓ LLaMA-3-8B (quantized 4-bit): fits in RAM
  ✓ BERT, GPT-2: very fast inference
  ✗ LLaMA-3-70B: too large (140GB+ for FP16)
""")


# ─────────────────────────────────────────────────────────────
# 6. Important Preprocessing for Pretrained Models
# ─────────────────────────────────────────────────────────────
print("── 6. Preprocessing Rules for Pretrained Models ──")
print("""
ImageNet-pretrained models expect:
  - Input size: typically 224×224 (some: 299×299, 384×384)
  - Pixel values: normalized with ImageNet mean/std
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

Transform pipeline:
    transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),           # [0,255] → [0,1]
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]    # ImageNet std
        ),
    ])

This is CRITICAL — wrong normalization significantly hurts accuracy.
""")


print("\n" + "=" * 60)
print("✓ Transfer Learning complete! Move on to: 11_save_load/")
print("=" * 60)
