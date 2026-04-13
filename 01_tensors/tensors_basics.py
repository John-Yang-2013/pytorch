"""
01 - Tensor Basics
==================
Tensors are the core data structure in PyTorch — like NumPy arrays but:
  - Can live on GPU / MPS (Apple Silicon) / CPU
  - Track gradients for automatic differentiation

Run: python 01_tensors/tensors_basics.py
"""

import torch
import numpy as np

print("=" * 60)
print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# 1. Creating Tensors
# ─────────────────────────────────────────────────────────────
print("\n── 1. Creating Tensors ──")

# From Python list
a = torch.tensor([1, 2, 3, 4])
print("From list:", a)  # tensor([1, 2, 3, 4])

# From nested list (2D)
b = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("2D tensor:\n", b)

# Special tensors
zeros = torch.zeros(3, 4)          # all zeros, shape (3,4)
ones = torch.ones(2, 3)            # all ones
rand = torch.rand(2, 3)            # uniform [0, 1)
randn = torch.randn(2, 3)          # standard normal
eye = torch.eye(3)                 # identity matrix
arange = torch.arange(0, 10, 2)   # [0, 2, 4, 6, 8]
linspace = torch.linspace(0, 1, 5) # 5 evenly spaced values

print("zeros:\n", zeros)
print("ones:\n", ones)
print("rand:\n", rand)
print("arange:", arange)
print("linspace:", linspace)


# ─────────────────────────────────────────────────────────────
# 2. Data Types (dtypes)
# ─────────────────────────────────────────────────────────────
print("\n── 2. Data Types ──")

# Default int -> torch.int64, float -> torch.float32
int_t = torch.tensor([1, 2, 3])
float_t = torch.tensor([1.0, 2.0, 3.0])
print("int dtype:", int_t.dtype)    # torch.int64
print("float dtype:", float_t.dtype)  # torch.float32

# Explicitly set dtype
float16 = torch.tensor([1.0, 2.0], dtype=torch.float16)
bool_t = torch.tensor([True, False, True], dtype=torch.bool)
print("float16:", float16.dtype)
print("bool:", bool_t)

# Cast (type conversion)
x = torch.tensor([1, 2, 3])
x_float = x.float()        # to float32
x_double = x.double()      # to float64
x_int = float_t.int()      # to int32
print("cast to float:", x_float.dtype)


# ─────────────────────────────────────────────────────────────
# 3. Tensor Properties
# ─────────────────────────────────────────────────────────────
print("\n── 3. Tensor Properties ──")

t = torch.randn(3, 4, 5)
print("Shape:", t.shape)          # torch.Size([3, 4, 5])
print("ndim:", t.ndim)            # 3
print("dtype:", t.dtype)          # torch.float32
print("device:", t.device)        # cpu
print("num elements:", t.numel()) # 60
print("size(0):", t.size(0))      # 3  — same as t.shape[0]


# ─────────────────────────────────────────────────────────────
# 4. Tensor Operations (Math)
# ─────────────────────────────────────────────────────────────
print("\n── 4. Math Operations ──")

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

print("x + y:", x + y)            # element-wise add
print("x - y:", x - y)
print("x * y:", x * y)            # element-wise multiply (NOT matrix mul)
print("x / y:", x / y)
print("x ** 2:", x ** 2)          # power
print("torch.sqrt(x):", torch.sqrt(x))
print("x.sum():", x.sum())        # sum all elements
print("x.mean():", x.mean())
print("x.max():", x.max())
print("x.min():", x.min())
print("x.abs():", torch.abs(torch.tensor([-1.0, 2.0, -3.0])))

# Matrix multiplication — CRITICAL in deep learning
A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
B = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

print("\nMatrix A:\n", A)
print("Matrix B:\n", B)
print("A @ B (matmul):\n", A @ B)          # preferred syntax
print("torch.matmul(A, B):\n", torch.matmul(A, B))  # same
print("A * B (element-wise):\n", A * B)    # NOT matrix mul!

# Dot product
u = torch.tensor([1.0, 2.0, 3.0])
v = torch.tensor([4.0, 5.0, 6.0])
print("Dot product:", torch.dot(u, v))      # 1*4 + 2*5 + 3*6 = 32


# ─────────────────────────────────────────────────────────────
# 5. Indexing & Slicing
# ─────────────────────────────────────────────────────────────
print("\n── 5. Indexing & Slicing ──")

t = torch.tensor([[10, 20, 30],
                  [40, 50, 60],
                  [70, 80, 90]])

print("t[0]:", t[0])           # first row: [10, 20, 30]
print("t[0, 1]:", t[0, 1])     # row 0, col 1: 20
print("t[:, 1]:", t[:, 1])     # all rows, col 1: [20, 50, 80]
print("t[1:, :2]:\n", t[1:, :2])  # rows 1+, cols 0-1
print("t[t > 30]:", t[t > 30])    # boolean indexing

# Fancy indexing
idx = torch.tensor([0, 2])
print("t[idx]:\n", t[idx])    # rows 0 and 2


# ─────────────────────────────────────────────────────────────
# 6. Shape Manipulation
# ─────────────────────────────────────────────────────────────
print("\n── 6. Shape Manipulation ──")

x = torch.arange(12)  # [0, 1, ..., 11]
print("Original:", x.shape)

reshaped = x.reshape(3, 4)       # new shape, same data
print("Reshaped (3,4):\n", reshaped)

reshaped_2 = x.reshape(2, 2, 3)  # 3D
print("Reshaped (2,2,3):\n", reshaped_2)

# view — like reshape but requires contiguous memory
viewed = x.view(4, 3)
print("Viewed (4,3):\n", viewed)

# Squeeze/Unsqueeze — add or remove dimensions of size 1
x = torch.tensor([1.0, 2.0, 3.0])  # shape (3,)
print("Original shape:", x.shape)

x_unsqueezed = x.unsqueeze(0)  # shape (1, 3) — adds batch dim
print("Unsqueeze(0):", x_unsqueezed.shape)

x_unsqueezed2 = x.unsqueeze(1)  # shape (3, 1)
print("Unsqueeze(1):", x_unsqueezed2.shape)

x_squeezed = x_unsqueezed.squeeze()  # back to (3,)
print("Squeezed:", x_squeezed.shape)

# Transpose and permute
m = torch.randn(2, 3)
print("m shape:", m.shape)
print("m.T shape:", m.T.shape)         # (3, 2)

t3d = torch.randn(2, 3, 4)
print("permute(0,2,1):", t3d.permute(0, 2, 1).shape)  # (2, 4, 3)

# Concatenate
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])
cat_rows = torch.cat([a, b], dim=0)    # (4, 2) — stack rows
cat_cols = torch.cat([a, b], dim=1)    # (2, 4) — stack cols
print("cat dim=0:\n", cat_rows)
print("cat dim=1:\n", cat_cols)

# Stack — new dimension
stacked = torch.stack([a, b], dim=0)   # (2, 2, 2)
print("stacked shape:", stacked.shape)


# ─────────────────────────────────────────────────────────────
# 7. Broadcasting
# ─────────────────────────────────────────────────────────────
print("\n── 7. Broadcasting ──")
# Broadcasting: smaller tensor is "expanded" to match larger shape
# Rules (from trailing dims): dims must be equal OR one of them must be 1

a = torch.tensor([[1, 2, 3],   # shape (2, 3)
                  [4, 5, 6]])
b = torch.tensor([10, 20, 30]) # shape (3,) → broadcasts to (2, 3)
print("a + b (broadcast):\n", a + b)

# Column broadcast
c = torch.tensor([[100], [200]])  # shape (2, 1) → broadcasts to (2, 3)
print("a + c (column broadcast):\n", a + c)


# ─────────────────────────────────────────────────────────────
# 8. NumPy Bridge
# ─────────────────────────────────────────────────────────────
print("\n── 8. NumPy Bridge ──")
# CPU tensors and NumPy arrays SHARE memory (zero-copy)

np_array = np.array([1.0, 2.0, 3.0])
tensor_from_np = torch.from_numpy(np_array)
print("From numpy:", tensor_from_np)

# Modifying numpy array changes tensor (shared memory!)
np_array[0] = 99.0
print("After np change:", tensor_from_np)  # also changes!

# Tensor → NumPy
t = torch.tensor([4.0, 5.0, 6.0])
np_from_t = t.numpy()
print("To numpy:", np_from_t)

# IMPORTANT: if tensor is on MPS/GPU, must move to CPU first
# np_from_gpu = gpu_tensor.cpu().numpy()


# ─────────────────────────────────────────────────────────────
# 9. Device Management (CPU / MPS / CUDA)
# ─────────────────────────────────────────────────────────────
print("\n── 9. Device Management ──")

# Auto-select best available device
device = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print("Using device:", device)

# Create tensor directly on device
x = torch.randn(3, 3, device=device)
print("Tensor on", device, ":\n", x)

# Move existing tensor to device
y = torch.tensor([1.0, 2.0, 3.0])
y = y.to(device)
print("Moved to device:", y.device)

# Move back to CPU (required before numpy())
y_cpu = y.cpu()
print("Back to CPU:", y_cpu)


# ─────────────────────────────────────────────────────────────
# 10. In-place Operations
# ─────────────────────────────────────────────────────────────
print("\n── 10. In-place Operations ──")
# In-place ops end with _ and modify tensor directly (saves memory)
# WARNING: can break autograd — avoid on tensors with requires_grad

x = torch.tensor([1.0, 2.0, 3.0])
x.add_(10)     # x += 10  (in-place)
print("After add_:", x)

x.mul_(2)      # x *= 2  (in-place)
print("After mul_:", x)

x.fill_(0)     # fill with value
print("After fill_:", x)


print("\n" + "=" * 60)
print("✓ Tensors module complete! Move on to: 02_autograd/")
print("=" * 60)
