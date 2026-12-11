# Compute-bound or memory-bound? A roofline experiment
# A computer can only go as fast as its slower limit: how many arithmetic
# operations it can do per second, or how many bytes it can fetch from memory
# per second. ARITHMETIC INTENSITY = operations / bytes moved tells which limit
# you hit. We work it out by hand for tiny cases, then time real operations on
# this machine (a CPU here; the same code runs on a Colab GPU).
# Your timings will differ from ours -- the shape of the result will not.

# %%
import time

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import torch

# Use a GPU if there is one, otherwise the CPU. The rest of the code is the same.
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# %%
# By hand first. A "FLOP" is one floating-point operation: one addition or one
# multiplication of decimal numbers. One float32 number takes 4 bytes.
#
# Adding two vectors of length 3, c = a + b:
#   operations: 3 additions                      -> 3 FLOPs
#   memory:     read 3 + 3 numbers, write 3      -> 9 numbers x 4 bytes = 36 bytes
# Multiplying two 2 x 2 matrices:
#   operations: 4 results, each a sum of 2 products: 2 multiplications + 2 additions
#               = 4 FLOPs per result, 4 x 4 = 16 FLOPs (the formula 2*n**3 gives 16)
#   memory:     read 4 + 4 numbers, write 4      -> 12 numbers x 4 bytes = 48 bytes
vector_flops, vector_bytes = 3, 9 * 4
matrix_flops, matrix_bytes = 2 * 2 ** 3, 12 * 4
print(f"vector add, length 3:  {vector_flops} FLOPs / {vector_bytes} bytes = {vector_flops / vector_bytes:.3f} FLOP per byte")
print(f"matrix multiply, 2x2:  {matrix_flops} FLOPs / {matrix_bytes} bytes = {matrix_flops / matrix_bytes:.3f} FLOP per byte")
print("A bigger matrix reuses each number many times, so its ratio keeps growing (n / 6).")


# %%
# A stopwatch. It runs the function once to warm up (the first call is slow),
# then several more times, and keeps the FASTEST time, which is the least
# disturbed by other programs on the machine.
def timeit(fn, repeats=5):
    fn()                                       # warm-up run, not timed
    if device == "cuda":
        torch.cuda.synchronize()               # a GPU works in the background: wait for it
    best = float("inf")                        # "infinity": any real time is smaller
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


# %%
# 1. Adding two vectors, c = a + b: 1 FLOP per element, 3 x 4 bytes moved per element.
# For each length we print speed (GFLOP/s = billions of operations per second),
# memory traffic (GB/s = billions of bytes per second) and the intensity.
print(f"\n{'vector add':<12}{'elements':>12}{'GFLOP/s':>10}{'GB/s':>9}{'FLOP/byte':>11}")
add_points = []
for n in [10**5, 10**6, 10**7]:
    a, b = torch.rand(n, device=device), torch.rand(n, device=device)
    t = timeit(lambda: torch.add(a, b))
    flops, bytes_moved = n, 3 * 4 * n
    add_points.append((flops / bytes_moved, flops / t / 1e9))
    print(f"{'':<12}{n:>12,}{flops / t / 1e9:>10.2f}{bytes_moved / t / 1e9:>9.1f}{flops / bytes_moved:>11.3f}")

# %%
# 2. Multiplying two n x n matrices, C = A @ B: 2*n**3 FLOPs on at least
# 3 * n**2 numbers of 4 bytes each. The bigger n is, the more work per byte.
print(f"\n{'matmul':<12}{'n':>12}{'GFLOP/s':>10}{'ms':>9}{'FLOP/byte':>11}")
mm_points = []
for n in [64, 256, 1024, 2048]:
    A, B = torch.rand(n, n, device=device), torch.rand(n, n, device=device)
    t = timeit(lambda: A @ B, repeats=3)
    flops, bytes_moved = 2 * n ** 3, 3 * 4 * n ** 2
    mm_points.append((flops / bytes_moved, flops / t / 1e9))
    print(f"{'':<12}{n:>12,}{flops / t / 1e9:>10.1f}{t * 1000:>9.2f}{flops / bytes_moved:>11.1f}")

# %%
# 3. Number formats: the same multiplication with 8, 4 and 2 bytes per number.
# Fewer bytes per number means less to move, and special hardware can be faster.
n = 1024
print(f"\nmatmul n={n} by number format:")
for dtype in [torch.float64, torch.float32, torch.bfloat16]:
    A = torch.rand(n, n, device=device).to(dtype)
    B = torch.rand(n, n, device=device).to(dtype)
    t = timeit(lambda: A @ B, repeats=3)
    print(f"  {str(dtype).replace('torch.', ''):<9} {2 * n ** 3 / t / 1e9:8.1f} GFLOP/s   "
          f"{A.element_size()} bytes per number")

# %%
# Draw both measurements. The x axis is intensity, the y axis is achieved speed.
# Both axes are logarithmic: each gridline is ten times the previous one.
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(*zip(*add_points), "o-", label="vector add (memory-bound)", color="#d9480f")
ax.loglog(*zip(*mm_points), "s-", label="matmul (compute-bound when large)", color="#4f46c8")
ax.set_xlabel("arithmetic intensity (FLOP per byte)")
ax.set_ylabel("achieved GFLOP/s")
ax.set_title(f"Roofline measurements on {device}")
ax.legend()
fig.tight_layout()
fig.savefig("roofline.png", dpi=110)  # script-only
print("\nsaved roofline.png")  # script-only
# notebook-only: plt.show()

# %%
# Vector addition reaches only a small fraction of the machine's arithmetic
# speed: it waits for memory. Large matrix multiplications reuse every number
# many times, so they come much closer to the arithmetic limit. That is why
# neural networks are built from matrix multiplications, and why GPUs
# (thousands of arithmetic units, very fast memory) suit them. A small matrix
# (n = 64) wastes the hardware: too little work per call.
# Try: on Colab, switch the runtime to GPU and run again. Which numbers grow
# the most -- the vector adds or the large matmuls?
