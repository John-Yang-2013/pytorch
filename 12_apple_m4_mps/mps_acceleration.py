"""
12 - Apple M4 MPS (Metal Performance Shaders) Acceleration
=============================================================
Apple Silicon (M1/M2/M3/M4) has a unified memory architecture
where CPU and GPU share the same RAM pool. PyTorch supports this
via the MPS (Metal Performance Shaders) backend.

Your M4 with 32GB RAM is excellent for deep learning:
  - 32GB unified memory beats most discrete GPUs which have 8-24GB VRAM
  - MPS accelerates training significantly vs CPU
  - Supports most PyTorch operations

Run: python 12_apple_m4_mps/mps_acceleration.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import time

print("=" * 60)
print("Apple M4 MPS — Metal Performance Shaders")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# 1. MPS Device Detection
# ─────────────────────────────────────────────────────────────
print("\n── 1. Detecting MPS ──")

print(f"PyTorch version: {torch.__version__}")
print(f"MPS available:   {torch.backends.mps.is_available()}")
print(f"MPS built:       {torch.backends.mps.is_built()}")

# The standard device selection pattern (use this in all your code)
device = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available()         else
    "cpu"
)
print(f"\nSelected device: {device}")

if device == "mps":
    print("\n✓ MPS is active — your M4 GPU will accelerate training!")
    print("  Apple M4 specs:")
    print("  - 38-core GPU (depending on model)")
    print("  - 32GB unified memory shared CPU+GPU")
    print("  - ~4x faster than CPU for most operations")


# ─────────────────────────────────────────────────────────────
# 2. Moving Tensors to MPS
# ─────────────────────────────────────────────────────────────
print("\n── 2. Tensor Operations on MPS ──")

# Create tensor directly on MPS
x_mps = torch.randn(1000, 1000, device=device)
y_mps = torch.randn(1000, 1000, device=device)

# Operations run on M4 GPU
z = x_mps @ y_mps   # matrix multiply on GPU
print(f"Matrix multiply on {device}: {z.shape}, device: {z.device}")

# All standard operations work the same
a = torch.rand(4, 5, device=device)
b = torch.norm(a)
print(f"Norm on {device}: {b.item():.4f}")

# Move between devices
cpu_tensor = torch.randn(100)
mps_tensor = cpu_tensor.to(device)   # CPU → MPS
back_to_cpu = mps_tensor.cpu()       # MPS → CPU (for numpy, printing, etc.)
print(f"Round-trip preserved: {torch.allclose(cpu_tensor, back_to_cpu)}")


# ─────────────────────────────────────────────────────────────
# 3. CPU vs MPS Benchmark
# ─────────────────────────────────────────────────────────────
print("\n── 3. CPU vs MPS Performance Benchmark ──")

SIZES = [(512, 512), (2048, 2048), (4096, 4096)]
REPEATS = 5

for size in SIZES:
    A = torch.randn(*size)
    B = torch.randn(*size)

    # CPU timing
    start = time.time()
    for _ in range(REPEATS):
        _ = A @ B
    cpu_time = (time.time() - start) / REPEATS

    # MPS timing
    if device == "mps":
        A_mps = A.to(device)
        B_mps = B.to(device)
        # Warmup
        _ = A_mps @ B_mps
        torch.mps.synchronize()

        start = time.time()
        for _ in range(REPEATS):
            _ = A_mps @ B_mps
        torch.mps.synchronize()  # wait for GPU to finish
        mps_time = (time.time() - start) / REPEATS

        speedup = cpu_time / mps_time
        print(f"  {size[0]}×{size[0]}: CPU={cpu_time*1000:.1f}ms, "
              f"MPS={mps_time*1000:.1f}ms, Speedup={speedup:.1f}x")
    else:
        print(f"  {size[0]}×{size[0]}: CPU={cpu_time*1000:.1f}ms, MPS not available")


# ─────────────────────────────────────────────────────────────
# 4. Neural Network Training on MPS
# ─────────────────────────────────────────────────────────────
print("\n── 4. Training Speed Comparison (CNN) ──")

class BenchmarkCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Linear(128 * 4 * 4, 10)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


BATCH_SIZE = 64
N_BATCHES = 10

# Create synthetic batch
X_bench = torch.randn(BATCH_SIZE, 3, 64, 64)
y_bench = torch.randint(0, 10, (BATCH_SIZE,))
loss_fn = nn.CrossEntropyLoss()

def run_benchmark(device_name, n_batches):
    model = BenchmarkCNN().to(device_name)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    X = X_bench.to(device_name)
    y = y_bench.to(device_name)

    # Warmup
    model.train()
    out = model(X)
    loss = loss_fn(out, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if device_name == "mps":
        torch.mps.synchronize()

    # Benchmark
    start = time.time()
    for _ in range(n_batches):
        out = model(X)
        loss = loss_fn(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if device_name == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - start

    return elapsed, loss.item()


# CPU
cpu_time, cpu_loss = run_benchmark("cpu", N_BATCHES)
print(f"  CPU:  {cpu_time:.3f}s for {N_BATCHES} batches "
      f"({cpu_time/N_BATCHES*1000:.1f}ms/batch)")

# MPS
if torch.backends.mps.is_available():
    mps_time, mps_loss = run_benchmark("mps", N_BATCHES)
    print(f"  MPS:  {mps_time:.3f}s for {N_BATCHES} batches "
          f"({mps_time/N_BATCHES*1000:.1f}ms/batch)")
    print(f"  Speedup: {cpu_time/mps_time:.2f}x faster on M4 GPU")


# ─────────────────────────────────────────────────────────────
# 5. MPS-Specific Tips and Gotchas
# ─────────────────────────────────────────────────────────────
print("\n── 5. MPS Tips & Gotchas ──")
print("""
✓ BEST PRACTICES:
  - Use device="mps" just like you'd use "cuda"
  - model.to(device) and tensor.to(device)
  - Call torch.mps.synchronize() when benchmarking timing
  - Set num_workers=0 in DataLoader (MPS doesn't support multiprocessing
    with shared memory the same way CUDA does on some PyTorch versions)

⚠ GOTCHAS / LIMITATIONS:
  - A small number of ops not yet supported on MPS → fall back to CPU
    (PyTorch prints a warning; set PYTORCH_ENABLE_MPS_FALLBACK=1 env var)
  - .numpy() requires moving to CPU first: tensor.cpu().numpy()
  - Not all dtypes supported on MPS (float64/double may not work)
  - MPS doesn't support ALL CUDA features (e.g., some custom CUDA ops)
  - torch.compile() has partial MPS support in 2.x

✓ MEMORY:
  - Unified memory means no explicit CPU↔GPU copies like NVIDIA
  - But still need .to(device) — it changes the dispatch path
  - 32GB is great! Can run 7B models at fp16, 13B with quantization

✓ ENVIRONMENT VARIABLES:
  export PYTORCH_ENABLE_MPS_FALLBACK=1  # auto-fallback unsupported ops to CPU
  export MPS_VISIBLE_DEVICES=0          # specific GPU (for multi-GPU Macs)
""")


# ─────────────────────────────────────────────────────────────
# 6. Mixed Precision (float16 on MPS)
# ─────────────────────────────────────────────────────────────
print("── 6. MPS Memory Info & float16 ──")

if torch.backends.mps.is_available():
    # Float16 on MPS for faster computation + less memory
    model_fp16 = BenchmarkCNN().to(device)
    x_fp16 = torch.randn(4, 3, 64, 64, device=device, dtype=torch.float16)

    # Convert model weights to float16
    model_fp16 = model_fp16.half()  # to float16
    out_fp16 = model_fp16(x_fp16)
    print(f"Float16 inference: input {x_fp16.dtype} → output {out_fp16.dtype}")

    # torch.autocast — mixed precision (available on MPS from 2.1+)
    model_mp = BenchmarkCNN().to(device)
    x_mp = torch.randn(4, 3, 64, 64, device=device)

    try:
        with torch.autocast(device_type='mps', dtype=torch.float16):
            out_mp = model_mp(x_mp)
        print(f"Autocast mixed precision: output {out_mp.dtype}")
        print("✓ torch.autocast works on MPS")
    except Exception as e:
        print(f"Note: autocast on MPS: {e}")
        print("  → Use model.half() directly for float16 on MPS")

    # Memory stats (MPS doesn't expose as much as CUDA)
    print(f"\nMPS driver allocated: {torch.mps.driver_allocated_memory() / 1024**2:.1f} MB")


# ─────────────────────────────────────────────────────────────
# 7. Running LLMs on Apple M4
# ─────────────────────────────────────────────────────────────
print("\n── 7. Running LLMs on Your M4 Mac ──")
print("""
Your 32GB M4 Mac can run these LLMs locally:

Via llama.cpp / ollama (easiest, no Python needed):
  ollama run llama3.2        # 3B model, very fast on M4
  ollama run llama3.1:8b     # 8B model, excellent
  ollama run mistral:7b      # 7B model
  ollama run deepseek-r1:8b  # 8B reasoning model

Via HuggingFace + MPS:
  from transformers import AutoModelForCausalLM, AutoTokenizer
  import torch

  model_id = "meta-llama/Llama-3.2-3B-Instruct"
  tokenizer = AutoTokenizer.from_pretrained(model_id)
  model = AutoModelForCausalLM.from_pretrained(
      model_id,
      torch_dtype=torch.float16,   # half precision
      device_map="mps",            # use Apple GPU
  )

  inputs = tokenizer("Hello, I am", return_tensors="pt").to("mps")
  outputs = model.generate(**inputs, max_new_tokens=50)
  print(tokenizer.decode(outputs[0]))

Models that fit in 32GB:
  ✓ Llama 3.2 3B (float16: ~6GB)
  ✓ Llama 3.1 8B (float16: ~16GB)
  ✓ Mistral 7B   (float16: ~14GB)
  ✓ Llama 3.1 8B (4-bit quantized: ~5GB, via bitsandbytes)
  ✓ Phi-3 mini (3.8B) — runs very fast
  ~ Llama 3.1 70B (4-bit: ~35GB — might be tight, use 2-bit)
  ✗ Llama 3.1 70B (float16: ~140GB — too large)

Install mlx for even faster LLM inference on Apple Silicon:
  pip install mlx mlx-lm
  mlx_lm.generate --model mlx-community/Llama-3.2-3B-Instruct-4bit \\
                  --prompt "Explain neural networks"
""")


print("\n" + "=" * 60)
print("✓ MPS module complete! Move on to: 13_custom_components/")
print("=" * 60)
