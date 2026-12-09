# Decision trees: readable rules learned from data
# A tree asks one yes/no question about one feature at each node, choosing
# the question that makes the resulting groups purest (lowest Gini impurity).
# Trained on the wine dataset: 178 wines from three cultivars, 13 chemical
# measurements.

# %%
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=1, stratify=data.target)


def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return 1 - np.sum(p ** 2)


print(f"Gini impurity of the whole training set: {gini(y_train):.3f}  (0 = pure)")

# %%
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_train, y_train)
print("\nA depth-2 tree, as rules:")
print(export_text(tree, feature_names=list(data.feature_names)))
print(f"test accuracy: {tree.score(X_test, y_test):.3f}")

# Check the first split by hand: how pure are the two sides?
f = tree.tree_.feature[0]
t = tree.tree_.threshold[0]
left, right = y_train[X_train[:, f] <= t], y_train[X_train[:, f] > t]
weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(y_train)
print(f"\nfirst split: {data.feature_names[f]} <= {t:.2f}")
print(f"  Gini left {gini(left):.3f}, right {gini(right):.3f}, weighted {weighted:.3f}")

# %%
# How deep should a tree be? The wine problem is easy; use the harder
# breast-cancer data (569 samples, 30 features) to see the trade-off.
from sklearn.datasets import load_breast_cancer
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.3, random_state=3, stratify=yc)
print("\nbreast cancer:  depth  leaves  train acc  test acc")
for depth in [1, 2, 3, 4, 6, 8, None]:
    m = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xc_train, yc_train)
    print(f"               {str(depth):>5}  {m.get_n_leaves():>6}  {m.score(Xc_train, yc_train):9.3f}  {m.score(Xc_test, yc_test):8.3f}")

# %%
# An unlimited tree keeps splitting until every leaf is pure: perfect on the
# training data, but it memorises noise. Limiting the depth (or the minimum
# samples per leaf) is the tree's version of regularisation. Small trees are
# also something a person can read and check -- see Chapter 39.
