# Support vector machines: the widest street, and bending with a kernel
# An SVM draws the boundary with the widest empty "street" between two classes.
# We check the street width by hand, then see how adding one new feature lets a
# straight line separate data that no straight line could separate before.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC

# Six points in the plane: three of class -1 (bottom left), three of class +1.
X = np.array([[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5]], dtype=float)
y = np.array([-1, -1, -1, 1, 1, 1])

# %%
# Fit a linear SVM. A very large C means "no point may enter the street".
# The boundary is the line w . x + b = 0, with w = (w1, w2) and a number b.
svm = SVC(kernel="linear", C=1000).fit(X, y)
w = svm.coef_[0]
b = svm.intercept_[0]
print("w =", w.round(3), "  b =", round(float(b), 3))

# The score w . x + b is +1 on one edge of the street and -1 on the other.
# Points exactly on an edge (score +1 or -1) are the support vectors.
print("\npoint    class   w.x + b")
for point, label in zip(X, y):
    print(f"{point}   {label:>2}   {w @ point + b:7.3f}")
print("support vectors:", svm.support_vectors_.tolist())

# %%
# Street width by hand: the two edges are the score = -1 and score = +1 lines,
# so the street is 2 divided by the length of w wide.
length_w = np.sqrt(w @ w)
print(f"\nlength of w = {length_w:.3f}  ->  street width = 2 / {length_w:.3f} = {2 / length_w:.3f}")

# Cross-check with Pythagoras: the two class -1 support vectors (2, 1) and
# (1, 2) lie on one edge, with midpoint (1.5, 1.5). The class +1 support vector
# (4, 4) lies on the other edge, straight across the street from that midpoint.
across = np.sqrt((4 - 1.5) ** 2 + (4 - 1.5) ** 2)
print(f"distance from (1.5, 1.5) to (4, 4) = sqrt(2.5^2 + 2.5^2) = {across:.3f}")

# %%
# The kernel idea. In one dimension, the points -1, 0, 1 belong to class 1 and
# the points further out to class 0. No single cut point splits them.
x = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
label = np.array([0, 0, 1, 1, 1, 0, 0])
best_cut = 0
for cut in x + 0.5:
    for flip in (1, -1):                 # class 1 on the right of the cut, or on the left
        predicted = (flip * (x - cut) > 0).astype(int)
        best_cut = max(best_cut, (predicted == label).mean())
print(f"\nbest accuracy of ANY single cut on the line: {best_cut:.3f}")

# Give each point a second number: x squared. Now the points sit on a curve
# (a parabola) and a flat cut at height 2 separates the classes.
x_squared = x ** 2
print("\n   x   x squared   class")
for a, b2, c in zip(x, x_squared, label):
    print(f"{a:>4.0f}   {b2:8.0f}   {c:>5}")
lifted = np.column_stack([x, x_squared])
predicted = (x_squared < 2).astype(int)
print(f"accuracy of the cut 'x squared < 2': {(predicted == label).mean():.3f}")

# %%
# A kernel does this lifting for us without writing the new column. The RBF
# kernel measures similarity to nearby points, which bends the boundary.
linear_1d = SVC(kernel="linear").fit(x.reshape(-1, 1), label)
rbf_1d = SVC(kernel="rbf", gamma=1, C=10).fit(x.reshape(-1, 1), label)
print(f"\nlinear SVM on x alone  : accuracy {linear_1d.score(x.reshape(-1, 1), label):.3f}")
print(f"RBF-kernel SVM on x    : accuracy {rbf_1d.score(x.reshape(-1, 1), label):.3f}")

# %%
# Draw the street (left) and the lifted points (right).
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]
ax.scatter(X[y == -1, 0], X[y == -1, 1], c="tab:blue", s=60, label="class -1")
ax.scatter(X[y == 1, 0], X[y == 1, 1], c="tab:orange", s=60, label="class +1")
ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1], s=220,
           facecolors="none", edgecolors="black", label="support vectors")
xs = np.linspace(0, 6, 50)
for level, style in [(0, "-"), (1, "--"), (-1, "--")]:
    # Solve w1*x + w2*y + b = level for y, so we can draw each line.
    ax.plot(xs, (level - b - w[0] * xs) / w[1], "k" + style, lw=1)
ax.set_xlim(0, 6)
ax.set_ylim(0, 6)
ax.set_aspect("equal")
ax.set_title("widest street between the classes")
ax.legend(loc="lower right", fontsize=8)
ax = axes[1]
ax.scatter(lifted[label == 0, 0], lifted[label == 0, 1], c="tab:blue", s=60, label="class 0")
ax.scatter(lifted[label == 1, 0], lifted[label == 1, 1], c="tab:orange", s=60, label="class 1")
ax.axhline(2, color="black", lw=1)
ax.set_xlabel("x")
ax.set_ylabel("x squared")
ax.set_title("add x squared: a flat cut now works")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("svm_margin.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Try: add a seventh point (3, 3) to class +1 and watch which points become the
# support vectors. Then set C=0.1 and see how the street changes.
