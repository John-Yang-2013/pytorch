# PyTorch Learning Project

> PyTorch version: **2.9.1** | Python: **3.12** | Platform: **Apple M4 (MPS)**

---

## 1. What is PyTorch?

PyTorch is an open-source **deep learning framework** originally developed by Meta AI Research (released 2016). It is now maintained by the Linux Foundation under the PyTorch Foundation. It is the **most widely used framework** in academic research and is rapidly growing in industry.

At its core, PyTorch provides:

| Component | Description |
|---|---|
| **Tensor library** | N-dimensional arrays (like NumPy) that run on GPU/CPU/MPS |
| **Autograd engine** | Automatic differentiation — computes gradients automatically |
| **Neural network library** (`torch.nn`) | Pre-built layers, losses, activations |
| **Optimizers** (`torch.optim`) | SGD, Adam, RMSProp, etc. |
| **Data utilities** (`torch.utils.data`) | Dataset, DataLoader, samplers |
| **Deployment tools** (`TorchScript`, `TorchServe`) | Export and serve models in production |

### PyTorch vs TensorFlow

| Feature | PyTorch | TensorFlow |
|---|---|---|
| Computation graph | Dynamic (eager by default) | Static (graph mode default) |
| Debugging | Native Python debugger works | More complex |
| Research adoption | Dominant | Declining in research |
| Production | TorchServe, ONNX | TF Serving, TFLite |
| Apple Silicon | MPS backend (native) | Limited |

---

## 2. What Can PyTorch Do?

PyTorch is the backbone of many AI applications:

- **Computer Vision** — image classification, object detection, segmentation (via `torchvision`)
- **Natural Language Processing** — text classification, translation, LLMs (via `torchtext`, `transformers`)
- **Large Language Models** — GPT, LLaMA, Mistral are all built on PyTorch
- **Reinforcement Learning** — training game-playing agents
- **Generative AI** — GANs, VAEs, Diffusion models (Stable Diffusion uses PyTorch)
- **Time Series & Signal Processing** — forecasting, audio (via `torchaudio`)
- **Recommendation Systems** — embedding-based retrieval
- **Scientific Computing** — physics simulations, protein folding (AlphaFold uses PyTorch)
- **Federated Learning** — privacy-preserving distributed training

---

## 3. Key Concepts to Know Before Writing Code

### 3.1 Tensors
The fundamental data structure. Like NumPy arrays but:
- Can live on GPU, MPS (Apple Silicon), or CPU
- Track gradients for automatic differentiation

### 3.2 Computational Graph & Autograd
PyTorch builds a **dynamic computation graph** as operations happen. When you call `.backward()`, it traverses this graph in reverse to compute gradients via the chain rule. This is "define-by-run" — unlike TensorFlow's old static graphs.

### 3.3 `nn.Module`
The base class for ALL neural networks. Every model, layer, and block inherits from it. It handles:
- Parameter registration (`.parameters()`)
- State management (`.train()` / `.eval()`)
- Serialization (`.state_dict()`)

### 3.4 Training Loop (The Core Cycle)
```
for each batch:
    1. Forward pass  → model(x) → predictions
    2. Compute loss  → loss_fn(predictions, labels)
    3. Zero gradients → optimizer.zero_grad()
    4. Backward pass → loss.backward()
    5. Update weights → optimizer.step()
```

### 3.5 Device Management
Code must explicitly move tensors/models to the target device:
```python
device = torch.device("mps")   # Apple Silicon
# device = torch.device("cuda") # NVIDIA GPU
# device = torch.device("cpu")  # CPU fallback
x = x.to(device)
model = model.to(device)
```

### 3.6 DataLoader & Dataset
- `Dataset`: defines HOW to load a single sample (`__getitem__`, `__len__`)
- `DataLoader`: batches, shuffles, parallelizes data loading

### 3.7 Loss Functions
Built-in: `nn.MSELoss`, `nn.CrossEntropyLoss`, `nn.BCELoss`, `nn.NLLLoss`, etc.

### 3.8 Optimizers
`torch.optim.SGD`, `torch.optim.Adam`, `torch.optim.AdamW`, etc.

### 3.9 Model Checkpointing
- Save: `torch.save(model.state_dict(), "model.pth")`
- Load: `model.load_state_dict(torch.load("model.pth"))`

### 3.10 `torch.no_grad()`
Disables gradient tracking during inference. Always use during eval/prediction to save memory and speed up computation.

---

## 4. Environment & Apple M4 Setup

### Can you run PyTorch on Apple M4 (32GB RAM)?

**Yes — and it's excellent.** Apple M4 chips are supported via the **MPS (Metal Performance Shaders)** backend, which gives near-GPU performance for most workloads.

| Feature | Apple M4 (32GB) |
|---|---|
| MPS backend | YES — hardware-accelerated |
| Unified memory | 32GB shared between CPU and GPU — huge advantage |
| Training medium models | Excellent (ResNet, BERT-base, small LLMs) |
| Inference | Very fast |
| Large model training | Possible up to ~13B param models with quantization |
| CUDA support | NO (CUDA is NVIDIA-only) |

### Setup Instructions

```bash
# 1. Create/activate your environment
pyenv activate ai-engineering

# 2. Install PyTorch (already includes MPS support on macOS)
pip install torch torchvision torchaudio

# 3. Verify MPS is available
python -c "import torch; print(torch.backends.mps.is_available())"
# Should print: True

# 4. Install other useful packages
pip install matplotlib numpy scikit-learn pandas jupyterlab
```

### Environment Options

| Environment | Use Case |
|---|---|
| **Local Mac (MPS)** | Development, medium models, learning |
| **Google Colab (free)** | Free T4 GPU, good for learning |
| **Kaggle Kernels** | Free P100/T4 GPU |
| **AWS/GCP/Azure** | Production training, A100s |
| **RunPod / Lambda Labs** | Affordable GPU rentals |

---

## 5. Example Code Index

Work through these files in order:

| # | File | Concepts Covered |
|---|---|---|
| 01 | `01_tensors/tensors_basics.py` | Tensor creation, dtypes, operations, indexing, broadcasting, NumPy bridge |
| 02 | `02_autograd/autograd_basics.py` | requires_grad, grad_fn, .backward(), gradient accumulation, no_grad |
| 03 | `03_neural_networks/nn_module.py` | nn.Module, Linear, ReLU, Sequential, parameters() |
| 04 | `04_training/training_loop.py` | Full training loop, MSELoss, CrossEntropyLoss, Adam, SGD |
| 05 | `05_data/datasets_dataloaders.py` | Custom Dataset, DataLoader, transforms, batching |
| 06 | `06_regression/linear_regression.py` | End-to-end linear regression from scratch |
| 07 | `07_classification/logistic_classification.py` | Binary & multi-class classification |
| 08 | `08_cnn/cnn_image_classification.py` | Conv2d, MaxPool2d, BatchNorm, MNIST/CIFAR classification |
| 09 | `09_rnn_lstm/sequence_model.py` | RNN, LSTM, GRU for sequences |
| 10 | `10_transfer_learning/pretrained_models.py` | torchvision models, fine-tuning, feature extraction |
| 11 | `11_save_load/model_persistence.py` | state_dict, full save, ONNX export |
| 12 | `12_apple_m4_mps/mps_acceleration.py` | MPS device, benchmarking CPU vs MPS |
| 13 | `13_custom_components/custom_layers.py` | Custom loss, layers, activations, hooks |
| 14 | `14_regularization/dropout_batchnorm.py` | Dropout, BatchNorm, weight decay, early stopping |

### Recommended Learning Path

```
Tensors → Autograd → nn.Module → Training Loop → Datasets
    → Regression → Classification → CNN → RNN → Transfer Learning
        → Save/Load → MPS → Custom Components → Regularization
```

---

## Quick Reference

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Device
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Tensor
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

# Model
model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1)).to(device)

# Training
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# Loop
for epoch in range(100):
    pred = model(x.to(device))
    loss = loss_fn(pred, target.to(device))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```
