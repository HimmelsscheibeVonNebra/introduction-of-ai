# Classification: logistic regression vs. k-nearest neighbours
# Logistic regression draws one straight boundary and outputs a probability.
# k-NN draws no boundary at all: it lets the k closest training points vote.
# First on a curved 2-D toy problem we can draw, then on real medical data.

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
fig.savefig("boundaries.png", dpi=100)
print("saved boundaries.png")
# notebook-only: plt.show()

# %%
# Real data: 569 breast-tissue samples, 30 measured features, benign or malignant.
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, random_state=0, stratify=data.target)
for name, clf in [("logistic regression, scaled", make_pipeline(StandardScaler(), LogisticRegression())),
                  ("k-NN, k=5, raw features", KNeighborsClassifier(5)),
                  ("k-NN, k=5, scaled", make_pipeline(StandardScaler(), KNeighborsClassifier(5)))]:
    clf.fit(X_train, y_train)
    print(f"{name:28} test accuracy {clf.score(X_test, y_test):.3f}")

# %%
# k=1 memorises the training set (train accuracy 1.00) and overfits; k=100
# smooths everything into one blob. Notice also that k-NN improves when the
# features are scaled: "nearest" means nothing when one feature is measured
# in thousands and another in fractions.
