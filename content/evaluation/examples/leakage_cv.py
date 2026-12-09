# Data leakage: a model that "works" on pure noise
# 100 samples, 5,000 random features, random labels. There is NOTHING to
# learn, so honest accuracy must be about 50%. Pick the 20 features most
# correlated with the labels -- using ALL the data -- then cross-validate,
# and the model looks excellent. Do the selection inside each fold, and the
# illusion disappears.

# %%
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)

# WRONG: feature selection sees every label, including the ones used for testing.
X_selected = SelectKBest(f_classif, k=20).fit_transform(X, y)
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_selected, y, cv=5)
print(f"selection BEFORE cross-validation: {leaky.mean():.2f} ± {leaky.std():.2f}   <- leakage")

# RIGHT: the selection step is part of the model, refitted inside every fold.
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
honest = cross_val_score(pipe, X, y, cv=5)
print(f"selection INSIDE each fold:        {honest.mean():.2f} ± {honest.std():.2f}   <- the truth")

# %%
# Cross-validation is itself a measurement with noise. Repeat it with
# different random splits of real data and watch the estimate move.
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
# Leakage comes in many disguises: scaling or imputing with statistics from
# the whole dataset, the same patient's scans in train and test, features
# recorded AFTER the outcome, or tuning hyperparameters on the test set.
# The rule: anything learned from data must be learned inside the training fold.
