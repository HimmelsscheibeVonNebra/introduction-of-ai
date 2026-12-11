# Many trees beat one tree; kernels bend a straight line
# First the idea behind ensembles with a by-hand vote count. Then a single
# decision tree, a random forest (bagging), gradient boosting and two support
# vector machines are compared with 5-fold cross-validation on two problems:
# curved 2-D "moons" and the breast-cancer data.

# %%
import math

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# %%
# Why does a vote help? Suppose each voter is right 70% of the time and the
# voters make their mistakes independently of each other.
# Three voters: the majority is right if all 3 are right, or exactly 2 are.
p = 0.7
three = p ** 3 + 3 * p ** 2 * (1 - p)
print(f"3 voters, each right {p:.0%}: the majority is right {three:.3f} of the time")


# The same for any odd number of voters n: add up the cases with more than n/2
# voters right. math.comb(n, k) counts the ways to pick which k voters are right.
def majority_right(n, p):
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


for n in [1, 3, 11, 101]:
    print(f"{n:>3} voters: {majority_right(n, p):.3f}")
print("(This only works if the mistakes are independent. A forest tries to make them so.)")

# %%
# Two problems and five models. The pipeline rescales every feature first
# (StandardScaler) because SVMs are sensitive to the size of the numbers.
problems = {
    "moons": make_moons(n_samples=400, noise=0.3, random_state=0),
    "breast cancer": load_breast_cancer(return_X_y=True),
}
models = {
    "decision tree": DecisionTreeClassifier(random_state=0),
    "random forest (200 trees)": RandomForestClassifier(n_estimators=200, random_state=0),
    "gradient boosting": GradientBoostingClassifier(random_state=0),
    "SVM, linear kernel": make_pipeline(StandardScaler(), SVC(kernel="linear")),
    "SVM, RBF kernel": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
}

# 5-fold cross-validation: split the data in 5 parts, train on 4, test on the
# remaining one, and repeat so every part is the test part once.
print(f"\n{'model':27}" + "".join(f"{p:>18}" for p in problems))
for name, model in models.items():
    row = []
    for X, y in problems.values():
        scores = cross_val_score(model, X, y, cv=5)
        row.append(f"{scores.mean():.3f} ± {scores.std():.3f}")
    print(f"{name:27}" + "".join(f"{r:>18}" for r in row))

# %%
# Look inside a random forest. Each tree sees a random sample of the rows
# (drawn with replacement, a "bootstrap") and a random part of the features,
# so the trees differ from one another.
X, y = problems["breast cancer"]
forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
trees = forest.estimators_
single = [t.predict(X) for t in trees[:25]]
agree = np.mean([np.mean(a == b) for i, a in enumerate(single) for b in single[i + 1:]])
print(f"\naverage agreement between two trees of the forest: {agree:.3f}")

# Which features does the forest rely on most?
names = load_breast_cancer().feature_names
top = np.argsort(forest.feature_importances_)[::-1][:5]
print("most important features:", [(str(names[i]), round(float(forest.feature_importances_[i]), 3)) for i in top])

# %%
# Draw where each model puts its boundary on the moons. Colour = predicted class.
Xm, ym = problems["moons"]
gx, gy = np.meshgrid(np.linspace(Xm[:, 0].min() - 0.5, Xm[:, 0].max() + 0.5, 200),
                     np.linspace(Xm[:, 1].min() - 0.5, Xm[:, 1].max() + 0.5, 200))
grid = np.column_stack([gx.ravel(), gy.ravel()])
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
for ax, (name, model) in zip(axes, models.items()):
    model.fit(Xm, ym)
    ax.contourf(gx, gy, model.predict(grid).reshape(gx.shape), alpha=0.3, cmap="coolwarm")
    ax.scatter(Xm[:, 0], Xm[:, 1], c=ym, cmap="coolwarm", s=6)
    ax.set_title(name, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig("ensembles_svm.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: set n_estimators in the random forest to 1, 10 and 50 and rerun the
# table. Where does adding trees stop helping? Then give the RBF SVM C=0.01 and
# C=100 on the moons: which value draws a wiggly boundary, and why?
