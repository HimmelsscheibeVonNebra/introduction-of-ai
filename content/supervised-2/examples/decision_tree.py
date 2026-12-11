# Decision trees: readable rules learned from data
# A tree asks one yes/no question about one feature at each step, choosing the
# question that leaves the two resulting groups as "pure" as possible. We first
# measure purity (Gini impurity) by hand, then let scikit-learn grow real trees.

# %%
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


# Gini impurity measures how mixed a group is: 0 means every item has the same
# label (pure), 0.5 is the most mixed a two-label group can be.
# Formula: 1 minus the sum, over the labels, of (share of that label) squared.
def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    share = counts / counts.sum()
    return 1 - np.sum(share ** 2)


# %%
# By hand on a tiny table: ten students, hours studied and whether they passed
# (1 = passed). Which question "studied more than t hours?" separates them best?
hours = np.array([1, 2, 2, 3, 4, 5, 6, 7, 8, 9])
passed = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
print(f"Gini of all ten students: {gini(passed):.3f}   (4 passed, 6 failed: quite mixed)")

print("\nthreshold   left gini   right gini   weighted gini")
best_t, best_w = None, 1.0
for t in [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]:
    left = passed[hours <= t]        # students who studied t hours or less
    right = passed[hours > t]        # students who studied more than t hours
    # Weighted average: a bigger group counts for more.
    weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(passed)
    print(f"   {t:>4}      {gini(left):.3f}       {gini(right):.3f}        {weighted:.3f}")
    if weighted < best_w:
        best_t, best_w = t, weighted
print(f"\nbest question: studied more than {best_t} hours?  (weighted Gini {best_w:.3f})")

# %%
# Now a real dataset: 178 wines from three cultivars (kinds of grape), each
# described by 13 chemical measurements. Keep 30% of the wines for testing.
data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=1, stratify=data.target)
print(f"\nGini impurity of the whole wine training set: {gini(y_train):.3f}  (0 = pure)")

# Grow a small tree: max_depth=2 allows at most two questions in a row.
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_train, y_train)
print("\nA depth-2 tree, as rules:")
print(export_text(tree, feature_names=list(data.feature_names)))
print(f"test accuracy: {tree.score(X_test, y_test):.3f}")

# %%
# Check the first question by hand, exactly as we did for the students.
f = tree.tree_.feature[0]            # which feature the top question uses
t = tree.tree_.threshold[0]          # and its threshold
left, right = y_train[X_train[:, f] <= t], y_train[X_train[:, f] > t]
weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(y_train)
print(f"first split: {data.feature_names[f]} <= {t:.2f}")
print(f"  Gini left {gini(left):.3f}, right {gini(right):.3f}, weighted {weighted:.3f}")

# %%
# How deep should a tree be? The wine problem is easy, so use the harder
# breast-cancer data (569 patients, 30 measurements) to see the trade-off.
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.3, random_state=3, stratify=yc)
print("\nbreast cancer:  depth  leaves  train acc  test acc")
for depth in [1, 2, 3, 4, 6, 8, None]:        # None = no limit
    m = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xc_train, yc_train)
    print(f"               {str(depth):>5}  {m.get_n_leaves():>6}  "
          f"{m.score(Xc_train, yc_train):9.3f}  {m.score(Xc_test, yc_test):8.3f}")

# %%
# Try: an unlimited tree is perfect on the training data but worse on new data:
# it memorised noise. Re-run the depth loop with min_samples_leaf=10 instead of
# max_depth. Does limiting leaf size protect the tree in the same way?
