"""
11 - Saving and Loading Models
================================
Persisting models is essential for:
  - Resuming interrupted training (checkpointing)
  - Deploying trained models
  - Sharing models with others

Best practice: save the state_dict, NOT the entire model object.

Run: python 11_save_load/model_persistence.py
"""

import torch
import torch.nn as nn
import os

print("=" * 60)
print("Saving and Loading Models")
print("=" * 60)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}\n")

# Ensure output directory
os.makedirs("11_save_load/checkpoints", exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 4)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        return self.fc3(x)


# ─────────────────────────────────────────────────────────────
# 1. Saving state_dict (RECOMMENDED)
# ─────────────────────────────────────────────────────────────
print("── 1. Save / Load state_dict (Recommended) ──")

model = MLP()
x = torch.randn(5, 10)
out_before = model(x)
print(f"Output before save: {out_before[0].tolist()}")

# Save
path = "11_save_load/checkpoints/model.pth"
torch.save(model.state_dict(), path)
print(f"✓ Saved state_dict to: {path}")
print(f"  File size: {os.path.getsize(path) / 1024:.1f} KB")

# Load: must create model instance first
model_loaded = MLP()             # same architecture
model_loaded.load_state_dict(torch.load(path, weights_only=True))
model_loaded.eval()

out_after = model_loaded(x)
print(f"Output after load:  {out_after[0].tolist()}")
print(f"Outputs match: {torch.allclose(out_before, out_after)}")


# ─────────────────────────────────────────────────────────────
# 2. Saving the entire model (NOT recommended — less portable)
# ─────────────────────────────────────────────────────────────
print("\n── 2. Save Whole Model (Not Recommended) ──")

# Saves architecture + weights + pickle metadata
# Breaks if you rename the class or change the file structure
whole_path = "11_save_load/checkpoints/whole_model.pth"
torch.save(model, whole_path)
print(f"✓ Saved whole model to: {whole_path}")
print(f"  File size: {os.path.getsize(whole_path) / 1024:.1f} KB  (larger)")

model_whole = torch.load(whole_path, weights_only=False)
model_whole.eval()
out = model_whole(x)
print(f"Loaded whole model, output matches: {torch.allclose(out_before, out)}")


# ─────────────────────────────────────────────────────────────
# 3. Training Checkpoints (save training state)
# ─────────────────────────────────────────────────────────────
print("\n── 3. Training Checkpoint (resume training) ──")
import torch.optim as optim

model = MLP()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5)

# Simulate some training
EPOCH = 10
LOSS = 0.42

# Save checkpoint — everything needed to resume
checkpoint = {
    'epoch': EPOCH,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'loss': LOSS,
    # Add any other metadata:
    'config': {'lr': 1e-3, 'batch_size': 32, 'hidden_size': 64},
}

ckpt_path = "11_save_load/checkpoints/checkpoint_epoch10.pth"
torch.save(checkpoint, ckpt_path)
print(f"✓ Saved checkpoint to: {ckpt_path}")

# Load checkpoint and resume
checkpoint = torch.load(ckpt_path, weights_only=False)

model_resumed = MLP()
optimizer_resumed = optim.Adam(model_resumed.parameters(), lr=1e-3)
scheduler_resumed = optim.lr_scheduler.StepLR(optimizer_resumed, step_size=5)

model_resumed.load_state_dict(checkpoint['model_state_dict'])
optimizer_resumed.load_state_dict(checkpoint['optimizer_state_dict'])
scheduler_resumed.load_state_dict(checkpoint['scheduler_state_dict'])
start_epoch = checkpoint['epoch'] + 1
best_loss = checkpoint['loss']
config = checkpoint['config']

print(f"Resumed from epoch {checkpoint['epoch']}, loss={best_loss}")
print(f"Training config: {config}")
print(f"Will continue from epoch {start_epoch}")


# ─────────────────────────────────────────────────────────────
# 4. Best Model Checkpointing
# ─────────────────────────────────────────────────────────────
print("\n── 4. Best Model Checkpointing (save only when validation improves) ──")

class EarlyStopping:
    """
    Saves model when validation metric improves.
    Stops training when it hasn't improved for 'patience' epochs.
    """

    def __init__(self, patience=5, min_delta=1e-4, path='best_model.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            print(f"    ✓ Val loss improved {self.best_loss:.4f} → {val_loss:.4f}")
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            print(f"    No improvement ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.early_stop = True
                print("    ✗ Early stopping triggered!")

early_stop = EarlyStopping(
    patience=3,
    path="11_save_load/checkpoints/best_model.pth"
)

# Simulate training with fluctuating val loss
val_losses = [0.8, 0.6, 0.55, 0.53, 0.54, 0.55, 0.56]
print("Simulating training with EarlyStopping:")
model = MLP()
for epoch, val_loss in enumerate(val_losses):
    early_stop(val_loss, model)
    if early_stop.early_stop:
        print(f"  Stopped at epoch {epoch+1}")
        break

print(f"\nBest validation loss: {early_stop.best_loss:.4f}")

# Load best model after training
model.load_state_dict(torch.load("11_save_load/checkpoints/best_model.pth",
                                  weights_only=True))
print("✓ Loaded best model weights")


# ─────────────────────────────────────────────────────────────
# 5. Cross-Device Loading (CPU ↔ GPU ↔ MPS)
# ─────────────────────────────────────────────────────────────
print("\n── 5. Cross-Device Loading ──")

# If model was saved from GPU but loading on CPU:
# torch.load(path, map_location='cpu')

# If model was saved on CPU, load to MPS:
# model.load_state_dict(torch.load(path, map_location=device))

# General cross-device loading:
loaded_state = torch.load(
    "11_save_load/checkpoints/model.pth",
    map_location=device,
    weights_only=True
)
model_cross = MLP()
model_cross.load_state_dict(loaded_state)
model_cross = model_cross.to(device)
print(f"✓ Loaded model on {device} regardless of where it was saved")


# ─────────────────────────────────────────────────────────────
# 6. State Dict Keys — inspection and transfer
# ─────────────────────────────────────────────────────────────
print("\n── 6. Inspecting State Dict ──")

state = model.state_dict()
print("State dict keys and shapes:")
for key, value in state.items():
    print(f"  {key}: {value.shape}")

# Partial loading (useful for transfer learning or architecture changes)
# Remove or rename keys to match your model's architecture
new_state = {k: v for k, v in state.items() if 'fc3' not in k}
print(f"\nPartial state dict (excluding fc3): {list(new_state.keys())}")


# ─────────────────────────────────────────────────────────────
# 7. ONNX Export — for cross-framework deployment
# ─────────────────────────────────────────────────────────────
print("\n── 7. ONNX Export ──")
print("""
ONNX (Open Neural Network Exchange) lets you:
  - Run PyTorch models in non-Python environments
  - Deploy to TensorRT, CoreML, OpenVINO, WebGL
  - Interop with other frameworks

    import torch.onnx

    dummy_input = torch.randn(1, 10)
    torch.onnx.export(
        model,
        dummy_input,
        "model.onnx",
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}},  # variable batch
        opset_version=17,
    )

    # Verify with onnxruntime
    import onnxruntime as ort
    sess = ort.InferenceSession("model.onnx")
    result = sess.run(None, {'input': dummy_input.numpy()})

For Apple Silicon deployment: CoreML via coremltools
    import coremltools as ct
    traced = torch.jit.trace(model, dummy_input)
    mlmodel = ct.convert(traced, inputs=[ct.TensorType(shape=(1,10))])
    mlmodel.save("model.mlpackage")
""")


print("\n" + "=" * 60)
print("✓ Save/Load complete! Move on to: 12_apple_m4_mps/")
print("=" * 60)
