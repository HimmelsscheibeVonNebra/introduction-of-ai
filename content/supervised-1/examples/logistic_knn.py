# Classification: logistic regression vs. k-nearest neighbours
# Logistic regression turns a score into a probability and draws one straight
# boundary. k-NN draws no boundary on purpose: the k closest training points
# vote. First the sigmoid and the loss by hand, then a curved 2-D toy problem
# we can draw, then real medical data.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def sigmoid(z):
    # Squashes any number into the range 0 to 1.
    return 1 / (1 + np.exp(-z))


# %%
# The sigmoid by hand: big negative scores -> near 0, 0 -> 0.5, big positive -> near 1.
for z in [-4, -2, 0, 2, 4]:
    print(f"score {z:2} -> probability {sigmoid(z):.3f}")

# Cross-entropy loss when the true class is 1: -log(p). Confident and wrong costs a lot.
for p in [0.9, 0.6, 0.1]:
    print(f"model says P(class 1) = {p}: loss = {-np.log(p):.3f}")

# %%
# A curved toy problem: two interleaving half-moons, 300 points.
X, y = make_moons(n_samples=300, noise=0.35, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

models = {
    "logistic regression": LogisticRegression(),
    "k-NN, k=1": KNeighborsClassifier(1),
    "k-NN, k=15": KNeighborsClassifier(15),
    "k-NN, k=100": KNeighborsClassifier(100),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name:20} train {model.score(X_train, y_train):.2f}   test {model.score(X_test, y_test):.2f}")

# %%
# Colour every point of the plane by the predicted probability; the black
# line is where the probability is exactly 0.5 (the decision boundary).
# (meshgrid lays a fine 300 x 300 grid of points over the plane; ravel and
# column_stack turn it into a list of (x, y) pairs the model can predict for.)
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
grid = np.column_stack([xx.ravel(), yy.ravel()])
fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, (name, model) in zip(axes, models.items()):
    zz = model.predict_proba(grid)[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=0.7)
    ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1)
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="RdBu", edgecolor="k", s=12)
    ax.set_title(name)
fig.tight_layout()
fig.savefig("boundaries.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Real data: 569 breast-tissue samples, 30 measurements each, benign or malignant.
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, random_state=0, stratify=data.target)
print("two of the 30 measurements, first sample:",
      f"mean area {data.data[0, 3]:.0f}, mean smoothness {data.data[0, 4]:.3f}")
for name, clf in [("logistic regression, scaled", make_pipeline(StandardScaler(), LogisticRegression())),
                  ("k-NN, k=5, raw features", KNeighborsClassifier(5)),
                  ("k-NN, k=5, scaled", make_pipeline(StandardScaler(), KNeighborsClassifier(5)))]:
    clf.fit(X_train, y_train)
    print(f"{name:28} test accuracy {clf.score(X_test, y_test):.3f}")

# %%
# Try: in the moons cell, add k-NN with k=5 and k=40 to the models. Which k
# gives the best test accuracy? Is it the same k that is best on training data?
