# Dimensionality reduction: 64 pixels down to 2 numbers
# Each 8x8 handwritten digit is a list of 64 pixel values: a point in a
# 64-dimensional space. PCA finds the few directions along which the digits
# differ most; keeping only those gives a smaller, simpler picture of the data.
# The labels are never used -- we colour the points by label only to look.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

digits = load_digits()
X = digits.data                       # 1797 rows (images) x 64 columns (pixels)
print("data shape:", X.shape)
print("the first image as 8x8 pixel values (0 = white, 16 = black):")
print(X[0].reshape(8, 8).astype(int))

# %%
# How much of the variation do the first n directions (components) keep?
pca = PCA().fit(X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
for n in [2, 5, 10, 20, 30]:
    print(f"{n:>2} components keep {cumulative[n - 1]:.0%} of the variance")

# %%
# PCA by hand: centre the data, then take the eigenvectors of the covariance
# matrix -- the directions in which the data is spread out the most.
Xc = X - X.mean(axis=0)
eigvals, eigvecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
top2 = eigvecs[:, np.argsort(eigvals)[::-1][:2]]
by_hand = Xc @ top2
same = np.allclose(np.abs(by_hand), np.abs(pca.transform(X)[:, :2]), atol=1e-6)
print("hand-made PCA matches scikit-learn (up to sign):", same)

# %%
# Compression: store a digit as n numbers instead of 64, then rebuild it.
rebuilt = {}
for n in [2, 10, 30]:
    pca_n = PCA(n_components=n).fit(X)
    rebuilt[n] = pca_n.inverse_transform(pca_n.transform(X[:1]))[0]
    print(f"{n:>2} numbers instead of 64: mean pixel error {np.abs(rebuilt[n] - X[0]).mean():.2f} (pixels 0-16)")

# %%
# Two 2-D maps of all 1797 digits: PCA (straight projection) and t-SNE (a map
# that only tries to keep each point's neighbours close).
xy_pca = pca.transform(X)[:, :2]
xy_tsne = TSNE(n_components=2, init="pca", random_state=0).fit_transform(X)


def same_digit_neighbour(points):
    # For every point, is its nearest neighbour an image of the same digit?
    nearest = NearestNeighbors(n_neighbors=2).fit(points).kneighbors(points)[1][:, 1]
    return (digits.target[nearest] == digits.target).mean()


print("\nshare of points whose nearest neighbour is the same digit:")
print(f"  all 64 pixels : {same_digit_neighbour(X):.0%}")
print(f"  PCA, 2 numbers: {same_digit_neighbour(xy_pca):.0%}")
print(f"  t-SNE map     : {same_digit_neighbour(xy_tsne):.0%}")

# %%
# Top row: one digit, rebuilt from 2, 10 and 30 numbers. Bottom: the two maps.
fig = plt.figure(figsize=(10, 7.2))
grid = fig.add_gridspec(2, 4, height_ratios=[1, 2.3])
pictures = [("original (64)", X[0])] + [(f"from {n} numbers", rebuilt[n]) for n in [2, 10, 30]]
for col, (title, image) in enumerate(pictures):
    ax = fig.add_subplot(grid[0, col])
    ax.imshow(image.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
for col, (title, xy) in enumerate([("PCA: 2 principal components", xy_pca), ("t-SNE map", xy_tsne)]):
    ax = fig.add_subplot(grid[1, 2 * col:2 * col + 2])
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=digits.target, cmap="tab10", s=5)
    ax.set_title(title)
fig.colorbar(sc, ax=ax, ticks=range(10), label="digit (used only for colour)")
fig.tight_layout()
fig.savefig("pca_digits.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: train a nearest-neighbour classifier on all 64 pixels and on the first
# 10 components only. Compare accuracy and speed. Then try n = 5 in the rebuild.
