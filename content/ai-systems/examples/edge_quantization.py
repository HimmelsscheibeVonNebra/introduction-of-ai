# Fewer bits per weight: quantisation for small devices
# A phone has only a few gigabytes of memory, so we store each weight in fewer
# bits. We round weights to whole numbers ("integers") and remember one scale
# factor. First by hand on four numbers, then on a random weight matrix, then
# for the memory of a 7-billion-parameter model.

# %%
import numpy as np

# By hand first. Four weights, stored with 8 bits (integers from -127 to 127).
# scale = largest absolute weight / 127, so that the biggest weight becomes 127.
# stored integer = round(weight / scale);  restored weight = integer * scale
weights = np.array([0.31, -0.74, 0.05, 0.90])
scale = np.abs(weights).max() / 127
stored = np.round(weights / scale).astype(int)
restored = stored * scale
print(f"scale = 0.90 / 127 = {scale:.6f}")
print("weights  :", weights)
print("stored   :", stored, "(small whole numbers, 1 byte each)")
print("restored :", np.round(restored, 4))
print("error    :", np.round(restored - weights, 4))


# %%
# The same steps as a function, for any number of bits.
# With b bits a signed integer goes from -(2**(b-1) - 1) to +(2**(b-1) - 1):
# 127 for 8 bits, 7 for 4 bits, 1 for 2 bits.
def quantise(w, bits):
    top = 2 ** (bits - 1) - 1
    scale = np.abs(w).max() / top
    stored = np.clip(np.round(w / scale), -top, top)
    return stored * scale                       # the restored (rounded) weights


# The same four weights with 4 bits: only the integers -7 ... 7 are available.
print("\n4-bit restored:", np.round(quantise(weights, 4), 4))
print("4-bit error   :", np.round(quantise(weights, 4) - weights, 4))

# %%
# A random weight matrix, like one layer of a network, and a random input.
# For each number of bits we measure two things: the average size of the error
# in the weights, and the error in the layer's OUTPUT, which is what matters.
rng = np.random.default_rng(0)
W = rng.normal(0, 0.1, (256, 256))
x = rng.normal(0, 1, 256)
exact = W @ x                                   # the output with the original weights
print(f"\n{'bits':>4} {'bytes per weight':>17} {'mean weight error':>18} {'output error':>13}")
print(f"{32:>4} {4:>17} {0.0:>18.4f} {0.0:>12.1%}")
for bits in [8, 4, 2]:
    W_hat = quantise(W, bits)
    weight_error = np.abs(W_hat - W).mean()
    output_error = np.linalg.norm(W_hat @ x - exact) / np.linalg.norm(exact)
    print(f"{bits:>4} {bits / 8:>17} {weight_error:>18.4f} {output_error:>12.1%}")

# %%
# Memory for the weights of a 7-billion-parameter model: parameters x bytes each.
# (1 gigabyte = 1e9 bytes.) This is the weights only, not the working memory.
n_params = 7e9
print(f"\n{'format':>8} {'bytes per weight':>17} {'memory for 7B weights':>22}")
for name, bytes_each in [("float32", 4), ("bf16", 2), ("int8", 1), ("int4", 0.5)]:
    print(f"{name:>8} {bytes_each:>17} {n_params * bytes_each / 1e9:>19.1f} GB")

# %%
# Try: change the matrix size or the scale 0.1 in rng.normal. Does the error at
# 4 bits change? Then put one huge weight (say 5.0) into W: the scale is set by
# the largest weight, so what happens to the error of all the others?
