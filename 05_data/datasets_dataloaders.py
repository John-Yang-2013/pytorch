"""
05 - Datasets and DataLoaders
==============================
Efficient data loading is just as important as the model.
PyTorch's data utilities:

  - torch.utils.data.Dataset  — defines HOW to load a single sample
  - torch.utils.data.DataLoader — batches, shuffles, parallelizes
  - torchvision.transforms    — image preprocessing pipeline

Run: python 05_data/datasets_dataloaders.py
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
import numpy as np

print("=" * 60)
print("Datasets and DataLoaders")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# 1. Custom Dataset
# ─────────────────────────────────────────────────────────────
print("\n── 1. Custom Dataset ──")
# Every custom Dataset must implement 3 methods:
#   __init__  — store data, setup transforms
#   __len__   — return size of dataset
#   __getitem__ — return one sample by index

class TabularDataset(Dataset):
    """A dataset for tabular (CSV-like) data."""

    def __init__(self, X, y, transform=None):
        self.X = X
        self.y = y
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # Return a single sample (x, label)
        x = self.X[idx]
        label = self.y[idx]

        if self.transform:
            x = self.transform(x)

        return x, label


# Create synthetic data
N = 1000
X = torch.randn(N, 10)
y = (X[:, 0] + X[:, 1] > 0).long()  # binary label

dataset = TabularDataset(X, y)
print(f"Dataset size: {len(dataset)}")
print(f"Sample 0: x={dataset[0][0].shape}, y={dataset[0][1].item()}")


# ─────────────────────────────────────────────────────────────
# 2. DataLoader
# ─────────────────────────────────────────────────────────────
print("\n── 2. DataLoader ──")

loader = DataLoader(
    dataset,
    batch_size=32,         # samples per batch
    shuffle=True,          # shuffle every epoch (for training)
    num_workers=0,         # parallel data loading workers (0=main process)
    pin_memory=False,      # True helps when using CUDA/MPS for faster transfer
    drop_last=False,       # whether to drop last incomplete batch
)

print(f"Number of batches: {len(loader)}")  # ceil(N / batch_size)

# Iterate one batch
X_batch, y_batch = next(iter(loader))
print(f"Batch X shape: {X_batch.shape}")   # (32, 10)
print(f"Batch y shape: {y_batch.shape}")   # (32,)

# Full iteration
for batch_idx, (X_batch, y_batch) in enumerate(loader):
    pass  # process batch
print(f"Iterated all {batch_idx+1} batches")


# ─────────────────────────────────────────────────────────────
# 3. Train / Validation / Test Split
# ─────────────────────────────────────────────────────────────
print("\n── 3. Train/Val/Test Split ──")

# Method 1: Manual index split (fast, no copy)
N = len(dataset)
train_end = int(0.7 * N)
val_end = int(0.85 * N)

indices = torch.randperm(N)  # random shuffle of indices
train_idx = indices[:train_end]
val_idx = indices[train_end:val_end]
test_idx = indices[val_end:]

from torch.utils.data import Subset
train_set = Subset(dataset, train_idx)
val_set = Subset(dataset, val_idx)
test_set = Subset(dataset, test_idx)
print(f"train: {len(train_set)}, val: {len(val_set)}, test: {len(test_set)}")

# Method 2: random_split
train_set2, val_set2, test_set2 = random_split(
    dataset, [700, 150, 150], generator=torch.Generator().manual_seed(42)
)
print(f"random_split: {len(train_set2)}, {len(val_set2)}, {len(test_set2)}")

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=64, shuffle=False)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)
print("Loaders created")


# ─────────────────────────────────────────────────────────────
# 4. Custom Dataset with File Loading
# ─────────────────────────────────────────────────────────────
print("\n── 4. Dataset Loading from Files ──")

class CSVDataset(Dataset):
    """Example of loading data from a CSV-like source."""

    def __init__(self, data, label_col=-1, normalize=True):
        self.data = torch.tensor(data[:, :label_col], dtype=torch.float32)
        self.labels = torch.tensor(data[:, label_col], dtype=torch.long)

        if normalize:
            # Normalize features to mean=0, std=1
            self.mean = self.data.mean(dim=0)
            self.std = self.data.std(dim=0) + 1e-8  # avoid div by 0
            self.data = (self.data - self.mean) / self.std

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


# Simulate CSV data
np.random.seed(42)
fake_csv = np.random.randn(500, 6)  # 5 features + 1 label
fake_csv[:, -1] = (fake_csv[:, 0] > 0).astype(float)

csv_dataset = CSVDataset(fake_csv)
print(f"CSVDataset size: {len(csv_dataset)}")
x0, y0 = csv_dataset[0]
print(f"  x shape: {x0.shape}, label: {y0.item()}")


# ─────────────────────────────────────────────────────────────
# 5. Transforms and Data Augmentation
# ─────────────────────────────────────────────────────────────
print("\n── 5. Transforms (for images — torchvision) ──")

# torchvision transforms are the standard for image preprocessing
# Typical train transform:
try:
    from torchvision import transforms

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),     # augmentation
        transforms.RandomCrop(32, padding=4),        # augmentation
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),                       # PIL → tensor, /255
        transforms.Normalize(                        # standardize
            mean=(0.4914, 0.4822, 0.4465),           # CIFAR-10 stats
            std=(0.2023, 0.1994, 0.2010)
        ),
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010)
        ),
    ])

    print("torchvision transforms defined!")

    # Usage with built-in datasets
    from torchvision import datasets
    # MNIST (auto-download if not cached)
    # mnist_train = datasets.MNIST(root='./data', train=True,
    #                              transform=transforms.ToTensor(),
    #                              download=True)

    print("Built-in datasets available: MNIST, CIFAR10, CIFAR100, ImageNet, ...")

except ImportError:
    print("torchvision not available — install with: pip install torchvision")


# ─────────────────────────────────────────────────────────────
# 6. Handling Imbalanced Datasets
# ─────────────────────────────────────────────────────────────
print("\n── 6. Imbalanced Datasets — WeightedRandomSampler ──")

# Simulate imbalanced dataset: 900 class-0, 100 class-1
num_class0, num_class1 = 900, 100
labels_imbalanced = torch.cat([
    torch.zeros(num_class0, dtype=torch.long),
    torch.ones(num_class1, dtype=torch.long),
])
X_imbalanced = torch.randn(num_class0 + num_class1, 5)

print(f"Class 0: {num_class0} samples, Class 1: {num_class1} samples")
print(f"Class ratio: {num_class0 / (num_class0+num_class1):.0%} / "
      f"{num_class1 / (num_class0+num_class1):.0%}")

# Compute sample weights: each sample gets weight = 1/class_count
class_counts = torch.bincount(labels_imbalanced)  # [900, 100]
class_weights = 1.0 / class_counts.float()         # [1/900, 1/100]
sample_weights = class_weights[labels_imbalanced]   # weight per sample

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True,  # allows oversampling of minority class
)

imbalanced_dataset = TabularDataset(X_imbalanced, labels_imbalanced)
balanced_loader = DataLoader(
    imbalanced_dataset,
    batch_size=32,
    sampler=sampler,   # use sampler INSTEAD of shuffle=True
)

# Verify: count classes in a few batches
counts = {0: 0, 1: 0}
for X_b, y_b in balanced_loader:
    for label in y_b.tolist():
        counts[label] += 1

print(f"After balancing — class 0: {counts[0]}, class 1: {counts[1]}")
print(f"Ratio: {counts[0]/(counts[0]+counts[1]):.0%} / "
      f"{counts[1]/(counts[0]+counts[1]):.0%}")


# ─────────────────────────────────────────────────────────────
# 7. IterableDataset — for streaming / infinite data
# ─────────────────────────────────────────────────────────────
print("\n── 7. IterableDataset ──")
# Use when data doesn't fit in memory or comes from a stream

from torch.utils.data import IterableDataset

class StreamingDataset(IterableDataset):
    """Generates synthetic data on-the-fly (simulates streaming)."""

    def __init__(self, num_samples, input_size):
        self.num_samples = num_samples
        self.input_size = input_size

    def __iter__(self):
        for _ in range(self.num_samples):
            x = torch.randn(self.input_size)
            y = (x.sum() > 0).long()
            yield x, y


stream = StreamingDataset(num_samples=100, input_size=5)
stream_loader = DataLoader(stream, batch_size=16)

for X_b, y_b in stream_loader:
    pass
print(f"Iterable dataset: {len(list(stream_loader))} batches of 16 from 100 samples")


# ─────────────────────────────────────────────────────────────
# 8. DataLoader with collate_fn — custom batching
# ─────────────────────────────────────────────────────────────
print("\n── 8. Custom collate_fn (variable-length sequences) ──")

class VariableLengthDataset(Dataset):
    """Sequences of different lengths — need custom collation."""

    def __init__(self, n=50):
        self.sequences = [torch.randn(torch.randint(5, 20, ()).item())
                          for _ in range(n)]
        self.labels = torch.randint(0, 2, (n,))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def pad_collate(batch):
    """Pad sequences to the same length within a batch."""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])

    # Pad to max length in this batch
    max_len = max(len(s) for s in sequences)
    padded = torch.zeros(len(sequences), max_len)
    for i, seq in enumerate(sequences):
        padded[i, :len(seq)] = seq

    return padded, torch.stack(list(labels)), lengths


vl_dataset = VariableLengthDataset(n=50)
vl_loader = DataLoader(vl_dataset, batch_size=8, collate_fn=pad_collate)

X_b, y_b, lengths = next(iter(vl_loader))
print(f"Padded sequences: {X_b.shape}")  # (8, max_len)
print(f"Labels: {y_b.shape}")
print(f"Lengths: {lengths.tolist()}")


print("\n" + "=" * 60)
print("✓ Datasets & DataLoaders complete! Move on to: 06_regression/")
print("=" * 60)
