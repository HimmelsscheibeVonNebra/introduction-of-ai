# Convolution by hand on a tiny picture
# A 7x7 picture that is dark on the left and bright on the right, and a 3x3
# filter that asks "is it brighter on the right than on the left?". Every
# multiply-and-add is done in plain Python so you can check it with a pencil.
# Then we see how padding and stride change the output size, and try pooling.

# %%
import numpy as np

# The picture: 0 = black, 9 = bright. Columns 0-2 are dark, columns 3-6 are bright.
image = np.array([[0, 0, 0, 9, 9, 9, 9]] * 7)
print("image (7 x 7):")
print(image)

# The filter: -1 in the left column, 0 in the middle, +1 in the right column.
edge_filter = np.array([[-1, 0, 1],
                        [-1, 0, 1],
                        [-1, 0, 1]])

# %%
# One position by hand: lay the filter on the 3x3 patch whose top-left corner
# is at row 0, column 1. Multiply the 9 pairs, then add the 9 products up.
patch = image[0:3, 1:4]
print("patch at row 0, column 1:")
print(patch)
products = patch * edge_filter
print("products, position by position:")
print(products)
print("sum =", products.sum())


# %%
# The whole convolution: slide the filter to every position and do the same.
def convolve(img, filt, padding=0, stride=1):
    k = filt.shape[0]
    if padding > 0:
        img = np.pad(img, padding)                 # add a border of zeros
    out_size = (img.shape[0] - k) // stride + 1
    out = np.zeros((out_size, out_size), dtype=int)
    for i in range(out_size):                      # row of the output
        for j in range(out_size):                  # column of the output
            r, c = i * stride, j * stride          # top-left corner of the patch
            out[i, j] = np.sum(img[r:r + k, c:c + k] * filt)
    return out


feature_map = convolve(image, edge_filter)
print("feature map (padding 0, stride 1):")
print(feature_map)

# The same filter turned on its side looks for horizontal edges.
# This picture has none, so the answer is zero everywhere.
print("horizontal-edge filter on the same picture:")
print(convolve(image, edge_filter.T))

# %%
# Output size = (H + 2 * padding - k) // stride + 1.
# Check the formula against the real output for four settings.
H, k = 7, 3
for padding, stride in [(0, 1), (1, 1), (0, 2), (1, 2)]:
    formula = (H + 2 * padding - k) // stride + 1
    real = convolve(image, edge_filter, padding, stride).shape[0]
    print(f"padding {padding}, stride {stride}: formula says {formula}, real output is {real} x {real}")

print("the picture with padding 1 (a border of zeros):")
print(np.pad(image, 1))

# %%
# Max pooling: cut a feature map into 2x2 blocks and keep the largest number of each block.
fmap = np.array([[1, 3, 0, 2],
                 [4, 2, 1, 0],
                 [0, 1, 5, 6],
                 [2, 0, 7, 1]])
pooled = np.zeros((2, 2), dtype=int)
for i in range(2):
    for j in range(2):
        block = fmap[2 * i:2 * i + 2, 2 * j:2 * j + 2]
        pooled[i, j] = block.max()
        print(f"block ({i}, {j}): {block.ravel().tolist()} -> keep {block.max()}")
print("after 2x2 max pooling:")
print(pooled)

# %%
# Try: make the bright part start at column 5 instead of 3 -- where does the
# band of large numbers move? Then multiply the filter by -1. What changes?
