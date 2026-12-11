# Clusters of other shapes: hierarchical clustering and DBSCAN
# Hierarchical clustering starts with every point on its own and keeps merging
# the two closest groups; the history of merges is drawn as a tree. DBSCAN grows
# groups through crowded regions and calls lonely points "noise".

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

# %%
# Hierarchical clustering by hand: five friends' homes on a map (in km).
names = ["Ana", "Ben", "Cho", "Dev", "Eli"]
homes = np.array([[0, 0], [1, 0], [5, 4], [6, 4], [6, 6]], dtype=float)
groups = [[i] for i in range(len(homes))]      # every home starts as its own group


def group_distance(a, b):
    # "Single linkage": the distance between the two closest members.
    return min(np.linalg.norm(homes[i] - homes[j]) for i in a for j in b)


while len(groups) > 1:
    # Measure every pair of groups and merge the closest pair.
    pairs = [(group_distance(groups[a], groups[b]), a, b)
             for a in range(len(groups)) for b in range(a + 1, len(groups))]
    d, a, b = min(pairs)
    print(f"merge {[names[i] for i in groups[a]]} + {[names[i] for i in groups[b]]} at distance {d:.2f}")
    merged = groups[a] + groups[b]
    groups = [g for n, g in enumerate(groups) if n not in (a, b)] + [merged]

# %%
# SciPy does the same merging; column 2 of its table holds the merge distances.
tree = linkage(homes, method="single")
print("SciPy merge distances:", tree[:, 2].round(2).tolist())

# %%
# Two interleaved half-moons. k-means looks for round groups; DBSCAN follows
# crowded regions, so it can find groups of any shape.
Xm, ym = make_moons(n_samples=400, noise=0.06, random_state=0)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xm)
db = DBSCAN(eps=0.2, min_samples=5).fit_predict(Xm)
print(f"\nmoons, ARI:  k-means {adjusted_rand_score(ym, km):.3f}   DBSCAN {adjusted_rand_score(ym, db):.3f}"
      f"   (DBSCAN noise points: {(db == -1).sum()})")

# DBSCAN's radius eps decides what counts as "crowded". Label -1 means noise.
print("\nDBSCAN with different radii (min_samples=5):")
for eps in [0.05, 0.1, 0.2, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(Xm)
    print(f"  eps={eps:<4}  clusters {len(set(lab) - {-1})}   noise points {(lab == -1).sum()}")

# %%
# Draw the tree of merges, then k-means and DBSCAN on the moons.
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
dendrogram(tree, labels=names, ax=axes[0])
axes[0].set_title("dendrogram of the five homes")
axes[0].set_ylabel("merge distance (km)")
axes[1].scatter(Xm[:, 0], Xm[:, 1], c=km, cmap="coolwarm", s=8)
axes[1].set_title("k-means on two moons")
axes[2].scatter(Xm[:, 0], Xm[:, 1], c=db, cmap="coolwarm", s=8)
axes[2].set_title("DBSCAN on two moons")
fig.tight_layout()
fig.savefig("hierarchy_dbscan.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: move Eli's home to (20, 20) and run the merging again: when does Eli join?
# Then try DBSCAN with min_samples=15 at eps=0.2. What changes, and why?
