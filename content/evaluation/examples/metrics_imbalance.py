# When 98% accuracy is useless
# First the four counts of a confusion matrix and the metrics built from them,
# worked by hand on 20 patients. Then a fraud-detection-style problem where only
# 2% of cases are positive: a model that always says "no" scores 98% accuracy
# and catches nothing, while precision, recall, F1 and ROC-AUC tell the truth.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

# %%
# By hand: 20 patients. 1 = really ill, 0 = healthy. The test said "ill" for
# some of them. 5 patients are really ill, 15 are healthy.
actual = np.array([1] * 5 + [0] * 15)
predicted = np.array([1, 1, 1, 0, 0] + [1] + [0] * 14)

# Count the four kinds of outcome.
tp = int(((predicted == 1) & (actual == 1)).sum())   # ill, and the test said ill
fn = int(((predicted == 0) & (actual == 1)).sum())   # ill, but the test said healthy (a miss)
fp = int(((predicted == 1) & (actual == 0)).sum())   # healthy, but the test said ill (a false alarm)
tn = int(((predicted == 0) & (actual == 0)).sum())   # healthy, and the test said healthy
print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}")

# The metrics are just fractions of those four counts.
accuracy = (tp + tn) / 20
precision = tp / (tp + fp)      # of the patients the test called ill, how many really are?
recall = tp / (tp + fn)         # of the really ill patients, how many did the test find?
f1 = 2 * precision * recall / (precision + recall)
print(f"accuracy {accuracy:.3f}   precision {precision:.3f}   recall {recall:.3f}   F1 {f1:.3f}")
print(f"always saying 'healthy' would score accuracy {15 / 20:.3f} and recall 0.000")

# %%
# ROC-AUC by hand. Give 3 ill and 4 healthy patients a risk score. AUC is the
# share of (ill, healthy) pairs in which the ill patient got the higher score.
ill_scores = [0.9, 0.8, 0.4]
healthy_scores = [0.7, 0.3, 0.2, 0.1]
wins = sum(1 for a in ill_scores for b in healthy_scores if a > b)
pairs = len(ill_scores) * len(healthy_scores)
print(f"\nill patient scored higher in {wins} of {pairs} pairs -> AUC {wins / pairs:.3f}")
check = roc_auc_score([1, 1, 1, 0, 0, 0, 0], ill_scores + healthy_scores)
print(f"scikit-learn's roc_auc_score agrees: {check:.3f}")

# %%
# Now the imbalanced problem: 20,000 cases, only 2% positive.
X, y = make_classification(n_samples=20_000, n_features=12, n_informative=5,
                           weights=[0.98], flip_y=0, class_sep=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
print(f"\npositives: {y_test.mean():.1%} of the test set ({y_test.sum()} cases)")


# One function that prints every metric on one line, so models are easy to compare.
def report(name, y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    auc = f"{roc_auc_score(y_true, scores):.3f}" if scores is not None else "  -  "
    print(f"{name:28} acc {accuracy_score(y_true, y_pred):.3f}  "
          f"prec {precision_score(y_true, y_pred, zero_division=0):.3f}  "
          f"rec {recall_score(y_true, y_pred):.3f}  F1 {f1_score(y_true, y_pred):.3f}  "
          f"AUC {auc}   TP {tp:3} FP {fp:4} FN {fn:3}")


# %%
# Three models. The first one always answers "no" (the most frequent class).
always_no = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
report("always 'no'", y_test, always_no.predict(X_test))

# Logistic regression gives each case a score between 0 and 1; "yes" if >= 0.5.
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
scores = model.predict_proba(X_test)[:, 1]
report("logistic regression @0.5", y_test, (scores >= 0.5).astype(int), scores)

# class_weight="balanced" makes a miss on the rare class count more in training.
balanced = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train, y_train)
b_scores = balanced.predict_proba(X_test)[:, 1]
report("class-weighted @0.5", y_test, (b_scores >= 0.5).astype(int), b_scores)

# %%
# Moving the threshold trades precision against recall. AUC does not change:
# it measures how well the scores RANK positives above negatives, at every
# threshold at once.
print("\nthreshold sweep for the plain logistic regression:")
for t in [0.5, 0.3, 0.2, 0.1, 0.05]:
    report(f"  threshold {t}", y_test, (scores >= t).astype(int), scores)

# %%
# Which threshold is "right" depends on costs, not on the data. If a missed
# fraud costs 50 times more than checking a false alarm, add up the cost of
# every threshold from 0.02 to 0.88 and keep the cheapest.
costs = {t: 50 * ((scores < t) & (y_test == 1)).sum() + ((scores >= t) & (y_test == 0)).sum()
         for t in np.arange(0.02, 0.9, 0.02)}
best = min(costs, key=costs.get)
print(f"\ncheapest threshold when a miss costs 50x a false alarm: {best:.2f} (total cost {costs[best]})")

# %%
# Draw precision and recall against the threshold, and the cost curve.
grid = np.arange(0.02, 0.9, 0.02)
prec = [precision_score(y_test, (scores >= t).astype(int), zero_division=0) for t in grid]
rec = [recall_score(y_test, (scores >= t).astype(int)) for t in grid]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(grid, prec, label="precision")
axes[0].plot(grid, rec, label="recall")
axes[0].set_xlabel("threshold")
axes[0].set_title("raising the threshold: precision up, recall down")
axes[0].legend()
axes[1].plot(grid, [costs[t] for t in grid], color="tab:red")
axes[1].axvline(best, color="gray", linestyle="--")
axes[1].set_xlabel("threshold")
axes[1].set_ylabel("total cost")
axes[1].set_title("cost when a miss costs 50 false alarms")
fig.tight_layout()
fig.savefig("metrics_imbalance.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: change the cost of a miss from 50 to 5 and then to 500. Where does the
# cheapest threshold move, and why? Then compute the F1-best threshold instead.
