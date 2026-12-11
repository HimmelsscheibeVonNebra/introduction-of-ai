# k-means from scratch, and when a Gaussian mixture does better
# k-means makes groups by repeating two steps: give every point to its nearest
# centre, then move every centre to the middle of its points. A Gaussian
# mixture model (GMM) is a softer version that also learns each group's shape.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

# %%
# Warm-up by hand: six numbers on a line (say, six students' quiz scores)
# split into k = 2 groups. The two centres start at the first two numbers.
points = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 13.0])
centres = np.array([1.0, 2.0])
group = None
for step in range(1, 10):
    # Assignment step: the distance from every point to every centre,
    # then the number of the nearest centre for each point.
    distance = np.abs(points[:, None] - centres[None, :])
    new_group = distance.argmin(axis=1)
    if group is not None and (new_group == group).all():
        print(f"step {step}: nothing changed, so k-means has finished")
        break
    group = new_group
    # Update step: every centre moves to the mean (average) of its points.
    centres = np.array([points[group == j].mean() for j in range(2)])
    print(f"step {step}: groups {group.tolist()}  ->  centres {centres.round(2).tolist()}")

# Inertia: the squared distance from each point to its own centre, added up.
inertia = ((points - centres[group]) ** 2).sum()
print(f"inertia = {inertia:.2f}")


# %%
# The same two steps for points in 2-D, written once as a function.
def kmeans(X, k, rng, iters=100):
    # Start from k data points chosen at random as the first centres.
    centres = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        # Squared distance from every point (rows) to every centre (columns).
        dist = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)                                     # assignment step
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])  # update step
        if np.allclose(new, centres):                                    # nothing moved: done
            break
        centres = new
    inertia = float(dist[np.arange(len(X)), labels].sum())
    return labels, centres, inertia


# Three round blobs of 100 points each, around (0, 0), (4, 4) and (0, 5).
rng = np.random.default_rng(0)
blobs = np.vstack([rng.normal(c, 0.6, size=(100, 2)) for c in [(0, 0), (4, 4), (0, 5)]])
blob_truth = np.repeat([0, 1, 2], 100)   # which blob each point really came from

# %%
# Choosing k: inertia always gets smaller as k grows, so we look for the
# "elbow" where one more cluster stops helping much.
print("\n k   inertia (sum of squared distances to the nearest centre)")
for k in range(1, 7):
    _, _, inertia = kmeans(blobs, k, np.random.default_rng(1))
    print(f"{k:>2}   {inertia:9.1f}")

labels, centres, _ = kmeans(blobs, 3, np.random.default_rng(1))
print("\nk-means on round blobs, agreement with the truth (ARI, 1 = perfect):",
      round(adjusted_rand_score(blob_truth, labels), 3))

# %%
# Now three blobs that have been stretched and slanted. k-means expects
# round groups; a Gaussian mixture learns each group's own shape.
X_raw, truth = make_blobs(n_samples=600, random_state=170)
stretched = X_raw @ np.array([[0.6, -0.6], [-0.4, 0.8]])
km_labels, _, _ = kmeans(stretched, 3, np.random.default_rng(1))
gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=0).fit(stretched)
gmm_labels = gmm.predict(stretched)
print("stretched clusters, ARI:  k-means", round(adjusted_rand_score(truth, km_labels), 3),
      "  GMM", round(adjusted_rand_score(truth, gmm_labels), 3))

# A GMM gives every point a probability for each group (a "soft" assignment).
probs = gmm.predict_proba(stretched)
unsure = probs.max(axis=1).argmin()      # the point whose best probability is the lowest
print("GMM soft assignment of a typical point:  ", probs[0].round(3))
print("GMM soft assignment of the least certain:", probs[unsure].round(3))

# %%
# Draw the three results side by side. Colour = the group each method chose.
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
fig.savefig("clusters.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: run kmeans on the blobs with five different seeds (np.random.default_rng(s)).
# Is the inertia always the same? Then give the GMM covariance_type="spherical"
# (round groups only) and watch what happens to the stretched clusters.
