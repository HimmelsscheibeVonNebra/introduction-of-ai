# Data leakage: a model that "works" on pure noise
# First, how k-fold cross-validation cuts the data, shown by hand. Then 100
# samples with 5,000 random features and random labels: there is NOTHING to
# learn, so honest accuracy must be about 50%. Pick the 20 features most
# correlated with the labels using ALL the data, then cross-validate, and the
# model looks excellent. Do the selection inside each fold and it disappears.

# %%
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# %%
# 5-fold cross-validation by hand on 10 items numbered 0 to 9. Each round, one
# fifth of the items is held out for testing and the other four fifths train.
items = np.arange(10)
for round_number, (train_idx, test_idx) in enumerate(KFold(n_splits=5).split(items), start=1):
    print(f"round {round_number}: train on {train_idx.tolist()}  test on {test_idx.tolist()}")
print("every item is tested exactly once")

# With rare positives, a plain split can leave a fold with none. "Stratified"
# folds keep the same share of positives in every fold.
labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
print("\npositives in each test fold (the first two items are positive):")
for name, splitter in [("plain", KFold(2)), ("stratified", StratifiedKFold(2))]:
    counts = [int(labels[test].sum()) for _, test in splitter.split(items, labels)]
    print(f"  {name:10} {counts}")

# %%
# Pure noise: 100 samples, 5000 random numbers each, and random 0/1 labels.
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)

# WRONG: feature selection sees every label, including the ones used for testing.
X_selected = SelectKBest(f_classif, k=20).fit_transform(X, y)
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_selected, y, cv=5)
print(f"\nselection BEFORE cross-validation: {leaky.mean():.2f} ± {leaky.std():.2f}   <- leakage")

# RIGHT: the selection step is part of the model, refitted inside every fold.
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
honest = cross_val_score(pipe, X, y, cv=5)
print(f"selection INSIDE each fold:        {honest.mean():.2f} ± {honest.std():.2f}   <- the truth")

# %%
# Cross-validation is itself a measurement with noise. Repeat it with
# different random splits of real data and watch the estimate move.
Xc, yc = load_breast_cancer(return_X_y=True)
models = {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
          "decision tree": DecisionTreeClassifier(random_state=0)}
print("\n5-fold CV accuracy, repeated with 10 different shuffles:")
results = {}
for name, model in models.items():
    means = [cross_val_score(model, Xc, yc, cv=KFold(5, shuffle=True, random_state=s)).mean()
             for s in range(10)]
    results[name] = np.array(means)
    print(f"  {name:20} {np.mean(means):.3f}  (range {min(means):.3f} - {max(means):.3f})")

# %%
# A paired comparison: the same 10 shuffles for both models.
diff = results["logistic regression"] - results["decision tree"]
print(f"\nlogistic regression minus tree: {diff.mean():+.3f} on average, "
      f"positive in {(diff > 0).sum()} of 10 repeats")

# %%
# Try: raise the number of noise features from 5000 to 50000. What happens to
# the leaky score, and why? Leakage has many disguises: scaling or filling in
# gaps with numbers from the whole dataset, the same patient in both train and
# test, or tuning settings on the test set. The rule: anything learned from
# data must be learned inside the training part only.
