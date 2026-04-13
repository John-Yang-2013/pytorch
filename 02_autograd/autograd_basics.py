"""
02 - Autograd: Automatic Differentiation
=========================================
PyTorch's autograd engine automatically computes gradients.
This is what makes neural network training possible.

Key idea: PyTorch builds a computation graph as you run operations.
When you call .backward(), it traverses this graph backwards (chain rule)
to compute the gradient of the loss w.r.t. every parameter.

Run: python 02_autograd/autograd_basics.py
"""

import torch

print("=" * 60)
print("Autograd — Automatic Differentiation")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# 1. requires_grad — tracking gradients
# ─────────────────────────────────────────────────────────────
print("\n── 1. requires_grad ──")

# By default, tensors do NOT track gradients
x = torch.tensor(3.0)
print("requires_grad by default:", x.requires_grad)  # False

# Tell PyTorch to track this tensor's gradient
x = torch.tensor(3.0, requires_grad=True)
print("requires_grad=True:", x.requires_grad)  # True

# Any tensor computed FROM a requires_grad tensor also tracks gradients
y = x ** 2      # y = x²
print("y:", y)
print("y.grad_fn:", y.grad_fn)  # PowBackward0 — tracks the operation


# ─────────────────────────────────────────────────────────────
# 2. .backward() — compute gradients
# ─────────────────────────────────────────────────────────────
print("\n── 2. .backward() ──")

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2         # y = x²
# dy/dx = 2x, at x=3 → dy/dx = 6

y.backward()       # compute gradients
print("x.grad:", x.grad)  # tensor(6.) ✓

# Another example: y = 3x³ + 2x + 1
x = torch.tensor(2.0, requires_grad=True)
y = 3 * x**3 + 2 * x + 1
# dy/dx = 9x² + 2, at x=2 → 9*4 + 2 = 38
y.backward()
print("dy/dx at x=2:", x.grad)  # tensor(38.)


# ─────────────────────────────────────────────────────────────
# 3. Gradient accumulation — zero_grad is essential!
# ─────────────────────────────────────────────────────────────
print("\n── 3. Gradient Accumulation ──")
# IMPORTANT: .grad ACCUMULATES — it adds to previous value
# This is why we call optimizer.zero_grad() in every training step!

x = torch.tensor(3.0, requires_grad=True)

for i in range(3):
    y = x ** 2
    y.backward()
    print(f"After backward #{i+1}: x.grad = {x.grad}")
    # Prints 6, 12, 18 — ACCUMULATING!

# Always zero gradients before the next backward pass
x.grad.zero_()
print("After zero_():", x.grad)  # tensor(0.)


# ─────────────────────────────────────────────────────────────
# 4. Gradients for vectors/matrices — Jacobian-vector product
# ─────────────────────────────────────────────────────────────
print("\n── 4. Vector Gradients ──")

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2 + 2 * x     # element-wise: y_i = x_i² + 2*x_i
# dy_i/dx_i = 2*x_i + 2

# For vector output, must provide gradient (upstream gradient)
# This computes: x.grad += dy/dx * upstream_grad
y.backward(torch.ones_like(y))  # upstream_grad = [1, 1, 1]
print("x:", x)
print("x.grad (dy/dx):", x.grad)  # [4, 6, 8] = [2*1+2, 2*2+2, 2*3+2]


# ─────────────────────────────────────────────────────────────
# 5. torch.no_grad() — disable gradient tracking
# ─────────────────────────────────────────────────────────────
print("\n── 5. torch.no_grad() ──")
# Use during inference (prediction) to:
# - Save memory (no graph stored)
# - Speed up computation

x = torch.tensor(3.0, requires_grad=True)

# Without no_grad — tracks gradient
y = x ** 2
print("Tracking grad:", y.requires_grad)  # True

# With no_grad — no tracking
with torch.no_grad():
    y = x ** 2
    print("In no_grad:", y.requires_grad)  # False

# Decorator form (common for inference functions)
@torch.no_grad()
def predict(model_output):
    return model_output * 2

# .detach() — creates a new tensor detached from the graph
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
z = y.detach()  # z is a tensor, no grad tracking
print("y.requires_grad:", y.requires_grad)  # True
print("z.requires_grad:", z.requires_grad)  # False
print("z value:", z)  # 9.0 — same value


# ─────────────────────────────────────────────────────────────
# 6. The Computation Graph
# ─────────────────────────────────────────────────────────────
print("\n── 6. Computation Graph Visual ──")

x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# Forward pass: y = w*x + b (like a single neuron)
u = w * x           # u = 6.0
y = u + b           # y = 7.0

# Loss (mean squared error with target=10)
target = torch.tensor(10.0)
loss = (y - target) ** 2   # (7-10)² = 9.0

print(f"x={x.item()}, w={w.item()}, b={b.item()}")
print(f"y = w*x + b = {y.item()}")
print(f"loss = (y - target)² = {loss.item()}")

# Backward pass computes all gradients at once
loss.backward()

# dloss/dw = 2*(y-target)*x = 2*(-3)*2 = -12
# dloss/db = 2*(y-target) = 2*(-3) = -6
# dloss/dx = 2*(y-target)*w = 2*(-3)*3 = -18
print(f"\ndloss/dw: {w.grad}")   # -12
print(f"dloss/db: {b.grad}")     # -6
print(f"dloss/dx: {x.grad}")     # -18


# ─────────────────────────────────────────────────────────────
# 7. Manual Gradient Descent — before using optimizers
# ─────────────────────────────────────────────────────────────
print("\n── 7. Manual Gradient Descent ──")
# This is what happens inside every optimizer

# Problem: find w such that f(w) = (w - 3)² is minimized
# Minimum is at w=3, f(3)=0

w = torch.tensor(0.0, requires_grad=True)
lr = 0.1  # learning rate

print(f"Initial w={w.item():.4f}")
for step in range(20):
    loss = (w - 3) ** 2             # forward pass
    loss.backward()                  # compute gradient: dloss/dw = 2*(w-3)

    with torch.no_grad():
        w -= lr * w.grad             # gradient descent step: w = w - lr * grad
    w.grad.zero_()                   # reset gradient for next step

    if step % 5 == 0:
        print(f"  Step {step:2d}: w={w.item():.4f}, loss={loss.item():.4f}")

print(f"Final w={w.item():.4f} (target: 3.0)")


# ─────────────────────────────────────────────────────────────
# 8. retain_graph — for multiple backward passes
# ─────────────────────────────────────────────────────────────
print("\n── 8. retain_graph ──")
# By default, the graph is freed after .backward()
# Use retain_graph=True if you need to call backward multiple times

x = torch.tensor(2.0, requires_grad=True)
y = x ** 3  # y = x³, dy/dx = 3x² = 12

y.backward(retain_graph=True)   # graph kept
print("First backward:", x.grad)  # 12

x.grad.zero_()
y.backward()                     # second backward (graph freed after this)
print("Second backward:", x.grad)  # 12 again

# Without retain_graph=True, the third call would raise an error


print("\n" + "=" * 60)
print("✓ Autograd module complete! Move on to: 03_neural_networks/")
print("=" * 60)
