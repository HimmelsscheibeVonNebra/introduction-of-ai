# Many trees beat one tree; kernels bend a straight line
# Compare a single decision tree, a random forest (bagging), gradient
# boosting and support vector machines with 5-fold cross-validation on two
# problems: curved 2-D "moons" and the breast-cancer data.

# %%
import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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

print(f"{'model':27}" + "".join(f"{p:>18}" for p in problems))
for name, model in models.items():
    row = []
    for X, y in problems.values():
        scores = cross_val_score(model, X, y, cv=5)
        row.append(f"{scores.mean():.3f} ± {scores.std():.3f}")
    print(f"{name:27}" + "".join(f"{r:>18}" for r in row))

# %%
# Why does averaging trees help? Each tree in a forest sees a bootstrap
# sample of the rows and a random subset of features, so their errors are
# partly independent -- and independent errors cancel when you vote.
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
# Read the table: on the curved moons the linear SVM is stuck with a straight
# line, while the RBF kernel and the ensembles can bend. On breast cancer a
# straight line is already enough, so the linear SVM is among the best, and
# the single tree is the weakest model on both problems. Averaging many trees
# fixes most of what is wrong with one. For tabular data, random forests and
# boosted trees are strong defaults.
