# When 98% accuracy is useless
# A fraud-detection-style problem where only 2% of cases are positive.
# A model that always says "no" scores 98% accuracy and catches nothing.
# Precision, recall, F1 and ROC-AUC tell the real story, and the decision
# threshold lets you trade one kind of error for the other.

# %%
import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20_000, n_features=12, n_informative=5,
                           weights=[0.98], flip_y=0, class_sep=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
print(f"positives: {y_test.mean():.1%} of the test set ({y_test.sum()} cases)")


def report(name, y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    auc = f"{roc_auc_score(y_true, scores):.3f}" if scores is not None else "  -  "
    print(f"{name:28} acc {accuracy_score(y_true, y_pred):.3f}  "
          f"prec {precision_score(y_true, y_pred, zero_division=0):.3f}  "
          f"rec {recall_score(y_true, y_pred):.3f}  F1 {f1_score(y_true, y_pred):.3f}  "
          f"AUC {auc}   TP {tp:3} FP {fp:4} FN {fn:3}")


# %%
always_no = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
report("always 'no'", y_test, always_no.predict(X_test))

model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
scores = model.predict_proba(X_test)[:, 1]
report("logistic regression @0.5", y_test, (scores >= 0.5).astype(int), scores)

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
# fraud costs 50 times more than checking a false alarm:
costs = {t: 50 * ((scores < t) & (y_test == 1)).sum() + ((scores >= t) & (y_test == 0)).sum()
         for t in np.arange(0.02, 0.9, 0.02)}
best = min(costs, key=costs.get)
print(f"\ncheapest threshold when a miss costs 50x a false alarm: {best:.2f} (total cost {costs[best]})")
