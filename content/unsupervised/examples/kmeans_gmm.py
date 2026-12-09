# k-means from scratch, and when a Gaussian mixture does better
# k-means alternates two steps: assign each point to the nearest centre,
# then move each centre to the mean of its points. A Gaussian mixture model
# (GMM) is the soft, probabilistic version, fitted with the EM algorithm:
# every cluster has its own shape (covariance), and every point belongs to
# every cluster with some probability.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def kmeans(X, k, rng, iters=100):
    centres = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        dist = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)   # (n, k)
        labels = dist.argmin(axis=1)                                     # assignment step
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])  # update step
        if np.allclose(new, centres):
            break
        centres = new
    inertia = float(dist[np.arange(len(X)), labels].sum())
    return labels, centres, inertia


rng = np.random.default_rng(0)
# Three round blobs
blobs = np.vstack([rng.normal(c, 0.6, size=(100, 2)) for c in [(0, 0), (4, 4), (0, 5)]])
blob_truth = np.repeat([0, 1, 2], 100)

# %%
# Choosing k: the "elbow" where adding clusters stops helping much.
print(" k   inertia (sum of squared distances to the nearest centre)")
for k in range(1, 7):
    _, _, inertia = kmeans(blobs, k, np.random.default_rng(1))
    print(f"{k:>2}   {inertia:9.1f}")

labels, centres, _ = kmeans(blobs, 3, np.random.default_rng(1))
print("\nk-means on round blobs, agreement with the truth (ARI, 1 = perfect):",
      round(adjusted_rand_score(blob_truth, labels), 3))

# %%
# Now three blobs that have been stretched and sheared by one linear map.
from sklearn.datasets import make_blobs
X_raw, truth = make_blobs(n_samples=600, random_state=170)
stretched = X_raw @ np.array([[0.6, -0.6], [-0.4, 0.8]])
km_labels, _, _ = kmeans(stretched, 3, np.random.default_rng(1))
gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=0).fit(stretched)
gmm_labels = gmm.predict(stretched)
print("stretched clusters, ARI:  k-means", round(adjusted_rand_score(truth, km_labels), 3),
      "  GMM", round(adjusted_rand_score(truth, gmm_labels), 3))
probs = gmm.predict_proba(stretched)
unsure = probs.max(axis=1).argmin()
print("GMM soft assignment of a typical point:  ", probs[0].round(3))
print("GMM soft assignment of the least certain:", probs[unsure].round(3))

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
axes[0].scatter(blobs[:, 0], blobs[:, 1], c=labels, cmap="viridis", s=8)
axes[0].scatter(centres[:, 0], centres[:, 1], c="red", marker="x", s=80)
axes[0].set_title("k-means, round blobs")
axes[1].scatter(stretched[:, 0], stretched[:, 1], c=km_labels, cmap="viridis", s=8)
axes[1].set_title("k-means, stretched clusters")
axes[2].scatter(stretched[:, 0], stretched[:, 1], c=gmm_labels, cmap="viridis", s=8)
axes[2].set_title("Gaussian mixture (EM)")
for ax in axes:
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("clusters.png", dpi=100)
print("saved clusters.png")
# notebook-only: plt.show()

# %%
# k-means assumes round clusters of similar size, so it cuts the stretched
# clusters across their long axis. The GMM learns each cluster's covariance
# and recovers the true groups. Like k-means, EM only finds a LOCAL optimum:
# try a few random_state values, or two clusters that almost touch.
