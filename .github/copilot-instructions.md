# GitHub Copilot Instructions

## Project
PyTorch learning project covering tensors, autograd, neural networks, training, CNNs, RNNs, transfer learning, and Apple Silicon MPS acceleration.

## Python Environment
Always use the `ai-engineering` pyenv virtualenv:
```bash
pyenv activate ai-engineering
```
- Python: 3.12
- PyTorch: 2.9.1 (with MPS support)

## Device Selection
All code must use this device selection pattern — never hardcode `"cpu"` or `"cuda"`:
```python
device = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()         else
    "cpu"
)
```

## Project Conventions
- **DataLoader**: use `num_workers=0` (MPS compatibility)
- **Inference**: always wrap in `torch.no_grad()` and call `model.eval()` first
- **Training**: always call `optimizer.zero_grad()` before `loss.backward()`
- **Saving**: save `model.state_dict()`, not the whole model; use `weights_only=True` when loading
- **Loss functions**: pass raw logits — do NOT apply softmax/sigmoid before `CrossEntropyLoss` or `BCEWithLogitsLoss`
- **Labels**: `CrossEntropyLoss` expects `torch.long` integer class indices, not one-hot

## File Structure
```
01_tensors/         tensors_basics.py
02_autograd/        autograd_basics.py
03_neural_networks/ nn_module.py
04_training/        training_loop.py
05_data/            datasets_dataloaders.py
06_regression/      linear_regression.py
07_classification/  logistic_classification.py
08_cnn/             cnn_image_classification.py
09_rnn_lstm/        sequence_model.py
10_transfer_learning/ pretrained_models.py
11_save_load/       model_persistence.py
12_apple_m4_mps/    mps_acceleration.py
13_custom_components/ custom_layers.py
14_regularization/  dropout_batchnorm.py
```

## Running Examples
```bash
pyenv activate ai-engineering
python 01_tensors/tensors_basics.py
```

## Hardware
- Apple M4, 32GB unified memory
- MPS backend is available and should be used for all tensor/model operations
- `torch.mps.synchronize()` required when benchmarking MPS timing
