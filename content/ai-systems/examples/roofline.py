# Compute-bound or memory-bound? A roofline experiment
# A processor can only go as fast as its slower limit: how many arithmetic
# operations per second it can do, or how many bytes per second it can move
# from memory. ARITHMETIC INTENSITY = FLOPs / bytes moved decides which limit
# you hit. Adding two vectors does 1 FLOP per 12 bytes; multiplying two n x n
# matrices does about 2n^3 FLOPs on 3 n^2 numbers. Measure both on this
# machine (CPU here; the same code runs on a Colab GPU). Your numbers will
# differ -- the shape of the result will not.

# %%
import time

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import torch

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


def timeit(fn, repeats=5):
    fn()                                       # warm-up
    if device == "cuda":
        torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


# %%
# 1. Element-wise addition: c = a + b. 1 FLOP per element, 3 x 4 bytes moved.
print(f"\n{'vector add':<12}{'elements':>12}{'GFLOP/s':>10}{'GB/s':>9}{'FLOP/byte':>11}")
add_points = []
for n in [10**5, 10**6, 10**7]:
    a, b = torch.rand(n, device=device), torch.rand(n, device=device)
    t = timeit(lambda: torch.add(a, b))
    flops, bytes_moved = n, 3 * 4 * n
    add_points.append((flops / bytes_moved, flops / t / 1e9))
    print(f"{'':<12}{n:>12,}{flops / t / 1e9:>10.2f}{bytes_moved / t / 1e9:>9.1f}{flops / bytes_moved:>11.3f}")

# %%
# 2. Matrix multiplication: C = A @ B. 2n^3 FLOPs, 3 n^2 x 4 bytes moved (at least).
print(f"\n{'matmul':<12}{'n':>12}{'GFLOP/s':>10}{'ms':>9}{'FLOP/byte':>11}")
mm_points = []
for n in [64, 256, 1024, 2048]:
    A, B = torch.rand(n, n, device=device), torch.rand(n, n, device=device)
    t = timeit(lambda: A @ B, repeats=3)
    flops, bytes_moved = 2 * n ** 3, 3 * 4 * n ** 2
    mm_points.append((flops / bytes_moved, flops / t / 1e9))
    print(f"{'':<12}{n:>12,}{flops / t / 1e9:>10.1f}{t * 1000:>9.2f}{flops / bytes_moved:>11.1f}")

# %%
# 3. Precision: the same matmul in float64, float32 and (where fast) bfloat16.
n = 1024
print(f"\nmatmul n={n} by number format:")
for dtype in [torch.float64, torch.float32, torch.bfloat16]:
    A = torch.rand(n, n, device=device).to(dtype)
    B = torch.rand(n, n, device=device).to(dtype)
    t = timeit(lambda: A @ B, repeats=3)
    print(f"  {str(dtype).replace('torch.', ''):<9} {2 * n ** 3 / t / 1e9:8.1f} GFLOP/s   "
          f"{A.element_size()} bytes per number")

# %%
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(*zip(*add_points), "o-", label="vector add (memory-bound)", color="#d9480f")
ax.loglog(*zip(*mm_points), "s-", label="matmul (compute-bound when large)", color="#4f46c8")
ax.set_xlabel("arithmetic intensity (FLOP per byte)")
ax.set_ylabel("achieved GFLOP/s")
ax.set_title(f"Roofline measurements on {device}")
ax.legend()
fig.tight_layout()
fig.savefig("roofline.png", dpi=110)
print("\nsaved roofline.png")
# notebook-only: plt.show()

# %%
# Vector addition achieves a tiny fraction of the machine's arithmetic speed:
# it waits for memory. Large matrix multiplications reuse every number many
# times, so they approach the arithmetic limit -- which is why neural networks
# are built from matrix multiplications, and why GPUs (thousands of arithmetic
# units, very high memory bandwidth) suit them. Small matmuls (n = 64) waste
# the hardware: too little work per call.
# Try: on Colab, switch the runtime to GPU and run again. Which numbers grow
# the most -- the vector adds or the large matmuls?
