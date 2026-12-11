# Filters on real digits: the slow way and the fast way (im2col)
# Four hand-made filters slide over handwritten digits. First with plain
# loops, which are easy to read but slow; then with im2col, which copies every
# patch into one row of a big table so the whole convolution becomes ONE
# matrix multiplication. Both give the same answer; im2col is much faster.

# %%
import time

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits


# x holds N images with C channels of H x W pixels: shape (N, C, H, W).
# w holds F filters, each with C slices of kh x kw weights: shape (F, C, kh, kw).
def conv_loops(x, w, stride=1, pad=0):
    N, C, H, W = x.shape
    F, _, kh, kw = w.shape
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    out = np.zeros((N, F, out_h, out_w))
    for n in range(N):                       # every image
        for f in range(F):                   # every filter
            for i in range(out_h):           # every output row
                for j in range(out_w):       # every output column
                    patch = x[n, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
                    out[n, f, i, j] = np.sum(patch * w[f])
    return out


# im2col: build a table with one row per patch (per image and position) and
# one column per pixel of the patch.
def im2col(x, kh, kw, stride=1, pad=0):
    N, C, H, W = x.shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    col = np.zeros((N, C, kh, kw, out_h, out_w))
    for i in range(kh):                      # loop only over the 3x3 filter positions
        for j in range(kw):
            col[:, :, i, j] = x[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride]
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1), out_h, out_w


def conv_im2col(x, w, stride=1, pad=0):
    F = w.shape[0]
    col, out_h, out_w = im2col(x, w.shape[2], w.shape[3], stride, pad)
    out = col @ w.reshape(F, -1).T           # one big matrix multiplication
    return out.reshape(x.shape[0], out_h, out_w, F).transpose(0, 3, 1, 2)


# %%
# 200 digits of 8x8 pixels, brightness scaled to 0..1, one channel each.
digits = load_digits()
x = digits.images[:200, None, :, :] / 16.0
print("images:", x.shape, "(images, channels, rows, columns)")

filters = np.array([
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],     # vertical edges (Sobel: a classic edge filter)
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],     # horizontal edges
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]],        # identity: copies the picture
    [[1, 1, 1], [1, 1, 1], [1, 1, 1]],        # blur: the average of 9 pixels
], dtype=float)[:, None, :, :] / np.array([4, 4, 1, 9])[:, None, None, None]
print("filters:", filters.shape, "(filters, channels, rows, columns)")

# %%
# im2col on a tiny picture, to see what the table looks like. A 3x3 picture and
# a 2x2 filter give 4 patches; each patch becomes one row of 4 numbers.
tiny = np.arange(9).reshape(1, 1, 3, 3)
tiny_filter = np.array([[1, 0],
                        [0, 2]]).reshape(1, 1, 2, 2)
print("tiny picture:")
print(tiny[0, 0])
table, _, _ = im2col(tiny, 2, 2)
print("im2col table (one row per patch):")
print(table)
print("table @ flattened filter:", (table @ tiny_filter.reshape(1, -1).T).ravel())
print("nested loops            :", conv_loops(tiny, tiny_filter).ravel())

# %%
# Time both versions on the same 200 images.
t = time.perf_counter()
slow = conv_loops(x, filters, pad=1)
t_loop = time.perf_counter() - t
t = time.perf_counter()
fast = conv_im2col(x, filters, pad=1)
t_col = time.perf_counter() - t
print("output:", fast.shape, "  same result:", np.allclose(slow, fast))
print(f"loops {t_loop * 1000:.0f} ms, im2col {t_col * 1000:.1f} ms (your timings will differ)")
print("the table im2col builds:", im2col(x, 3, 3, pad=1)[0].shape, "(one row per patch, one column per patch pixel)")


# %%
# Max pooling with 2x2 blocks: reshape so that every block gets its own two
# axes, then take the largest value over those axes.
def max_pool(x, size=2):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // size, size, W // size, size).max(axis=(3, 5))


pooled = max_pool(fast)
print("after 2x2 max pooling:", pooled.shape, "-- a quarter of the numbers, the strongest kept")

# %%
# Draw the first digit and what each filter makes of it.
names = ["vertical edges", "horizontal edges", "identity", "blur"]
fig, axes = plt.subplots(1, 5, figsize=(10, 2.3))
axes[0].imshow(x[0, 0], cmap="gray_r")
axes[0].set_title(f"input: {digits.target[0]}")
for ax, k, name in zip(axes[1:], range(4), names):
    ax.imshow(fast[0, k], cmap="RdBu_r")
    ax.set_title(name)
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig("filters.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: design a 3x3 filter for diagonal strokes, add it to `filters` and look
# at its answer on a "7". Then compare the timing with 1000 images.
