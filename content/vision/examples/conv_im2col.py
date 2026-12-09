# Convolution from scratch, the slow way and the fast way (im2col)
# A convolution slides a small filter over an image and takes a dot product at
# every position. Written as four nested loops it is easy to read and slow.
# im2col copies every image patch into one row of a matrix, so the whole
# convolution becomes ONE matrix multiplication -- the trick used in "Deep
# Learning from Scratch" and, in spirit, by GPU libraries.

# %%
import time

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits


def conv_loops(x, w, stride=1, pad=0):
    """x: (N, C, H, W) images, w: (F, C, kh, kw) filters -> (N, F, out_h, out_w)."""
    N, C, H, W = x.shape
    F, _, kh, kw = w.shape
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    out = np.zeros((N, F, out_h, out_w))
    for n in range(N):
        for f in range(F):
            for i in range(out_h):
                for j in range(out_w):
                    patch = x[n, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
                    out[n, f, i, j] = np.sum(patch * w[f])
    return out


def im2col(x, kh, kw, stride=1, pad=0):
    N, C, H, W = x.shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    col = np.zeros((N, C, kh, kw, out_h, out_w))
    for i in range(kh):                       # loop only over the filter size
        for j in range(kw):
            col[:, :, i, j] = x[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride]
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1), out_h, out_w


def conv_im2col(x, w, stride=1, pad=0):
    F = w.shape[0]
    col, out_h, out_w = im2col(x, w.shape[2], w.shape[3], stride, pad)
    out = col @ w.reshape(F, -1).T            # one big matrix multiplication
    return out.reshape(x.shape[0], out_h, out_w, F).transpose(0, 3, 1, 2)


# %%
digits = load_digits()
x = digits.images[:200, None, :, :] / 16.0   # (200, 1, 8, 8)
filters = np.array([
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],     # vertical edges (Sobel)
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],     # horizontal edges
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]],        # identity
    [[1, 1, 1], [1, 1, 1], [1, 1, 1]],        # blur (box filter)
], dtype=float)[:, None, :, :] / np.array([4, 4, 1, 9])[:, None, None, None]

t = time.perf_counter(); slow = conv_loops(x, filters, pad=1); t_loop = time.perf_counter() - t
t = time.perf_counter(); fast = conv_im2col(x, filters, pad=1); t_col = time.perf_counter() - t
print("output shape:", fast.shape, "  same result:", np.allclose(slow, fast))
print(f"loops {t_loop * 1000:.0f} ms, im2col {t_col * 1000:.1f} ms  (your timings will differ)")

# %%
def max_pool(x, size=2):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // size, size, W // size, size).max(axis=(3, 5))


pooled = max_pool(fast)
print("after 2x2 max pooling:", pooled.shape, "-- a quarter of the values, the strongest responses kept")

# %%
names = ["vertical edges", "horizontal edges", "identity", "blur"]
fig, axes = plt.subplots(1, 5, figsize=(10, 2.3))
axes[0].imshow(x[0, 0], cmap="gray_r"); axes[0].set_title(f"input: {digits.target[0]}")
for ax, k, name in zip(axes[1:], range(4), names):
    ax.imshow(fast[0, k], cmap="RdBu_r"); ax.set_title(name)
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig("filters.png", dpi=100)
print("saved filters.png")
# notebook-only: plt.show()
