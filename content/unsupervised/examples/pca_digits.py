# Dimensionality reduction: 64 pixels down to 2 numbers
# Each 8x8 handwritten digit is a point in 64-dimensional space. Principal
# component analysis (PCA) finds the directions of greatest variance; keeping
# only the first few gives a compressed picture of the data. No labels are
# used -- we colour the points by their labels only to see what PCA found.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_digits, make_moons
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

digits = load_digits()
X = digits.data                                   # (1797, 64)
print("data shape:", X.shape)

pca = PCA().fit(X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
for n in [2, 5, 10, 20, 30]:
    print(f"{n:>2} components keep {cumulative[n - 1]:.0%} of the variance")

# %%
# PCA by hand: centre the data, take the eigenvectors of the covariance matrix.
Xc = X - X.mean(axis=0)
eigvals, eigvecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
top2 = eigvecs[:, np.argsort(eigvals)[::-1][:2]]
by_hand = Xc @ top2
same = np.allclose(np.abs(by_hand), np.abs(pca.transform(X)[:, :2]), atol=1e-6)
print("hand-made PCA matches scikit-learn (up to sign):", same)

# Compression: rebuild one digit from 10 components.
pca10 = PCA(n_components=10).fit(X)
rebuilt = pca10.inverse_transform(pca10.transform(X[:1]))
print(f"one digit stored as 10 numbers instead of 64; mean pixel error {np.abs(rebuilt - X[:1]).mean():.2f} (pixels 0-16)")

# %%
xy = pca.transform(X)[:, :2]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sc = axes[0].scatter(xy[:, 0], xy[:, 1], c=digits.target, cmap="tab10", s=6)
axes[0].set_title("digits projected onto 2 principal components")
axes[0].set_xlabel("PC 1"); axes[0].set_ylabel("PC 2")
fig.colorbar(sc, ax=axes[0], ticks=range(10))

# %%
# A different kind of structure: two interleaved half-moons. k-means looks
# for round groups; DBSCAN grows clusters through dense regions and marks
# isolated points as noise.
Xm, ym = make_moons(n_samples=400, noise=0.06, random_state=0)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xm)
db = DBSCAN(eps=0.2, min_samples=5).fit_predict(Xm)
print(f"\nmoons, ARI:  k-means {adjusted_rand_score(ym, km):.3f}   DBSCAN {adjusted_rand_score(ym, db):.3f}"
      f"   (DBSCAN noise points: {(db == -1).sum()})")
axes[1].scatter(Xm[:, 0], Xm[:, 1], c=db, cmap="coolwarm", s=8)
axes[1].set_title("DBSCAN on two moons")
fig.tight_layout()
fig.savefig("pca_dbscan.png", dpi=100)
print("saved pca_dbscan.png")
# notebook-only: plt.show()
