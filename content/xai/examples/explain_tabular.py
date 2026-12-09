# Explaining a tabular model: importance, Shapley values, counterfactuals
# A gradient-boosted model predicts whether a (synthetic) loan is repaid.
# We ask four questions, each with its own tool:
#   which features matter overall?        -> permutation importance
#   why THIS prediction?                  -> Shapley values (computed exactly)
#   how does the output change with x?    -> partial dependence
#   what would have to change?            -> a counterfactual
# Then we build a case where the importance ranking misleads.

# %%
from itertools import combinations
from math import factorial

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 4000
FEATURES = ["income", "debt_ratio", "years_employed", "late_payments", "age"]
income = rng.normal(50, 15, n).clip(10, 120)              # thousands per year
debt_ratio = rng.beta(2, 5, n)                            # 0..1
years = rng.exponential(5, n).clip(0, 40)
late = rng.poisson(0.7, n)
age = rng.normal(40, 12, n).clip(20, 75)
X = np.column_stack([income, debt_ratio, years, late, age])
# The true rule uses income, debt and late payments -- NOT age.
logit = 0.04 * (income - 50) - 4.0 * (debt_ratio - 0.3) + 0.08 * years - 0.9 * late + 0.6
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
model = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
print(f"test accuracy {model.score(X_test, y_test):.3f}")

# %%
# 1. Permutation importance: shuffle one column, measure how much accuracy drops.
def permutation_importance(model, X, y, repeats=10, seed=0):
    r = np.random.default_rng(seed)
    base = model.score(X, y)
    drops = []
    for j in range(X.shape[1]):
        d = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = r.permutation(Xp[:, j])
            d.append(base - model.score(Xp, y))
        drops.append(np.mean(d))
    return np.array(drops)


imp = permutation_importance(model, X_test, y_test)
print("\npermutation importance (accuracy drop when the column is shuffled):")
for j in np.argsort(-imp):
    print(f"  {FEATURES[j]:15} {imp[j]:+.3f}")

# %%
# 2. Shapley values for one applicant. Each feature's value is its average
#    marginal contribution over all orders in which features could be "revealed".
#    A missing feature is replaced by values from a background sample.
background = X_train[rng.choice(len(X_train), 200, replace=False)]


def value(model, x, subset):
    """Expected P(repaid) when the features in `subset` are fixed to x."""
    Z = background.copy()
    Z[:, list(subset)] = x[list(subset)]
    return model.predict_proba(Z)[:, 1].mean()


def shapley(model, x):
    d = len(x)
    phi = np.zeros(d)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for size in range(d):
            for S in combinations(others, size):
                w = factorial(size) * factorial(d - size - 1) / factorial(d)
                phi[j] += w * (value(model, x, S + (j,)) - value(model, x, S))
    return phi


x = X_test[np.argmin(model.predict_proba(X_test)[:, 1])]   # the least likely to repay
phi = shapley(model, x)
base = value(model, x, ())
print(f"\napplicant: " + ", ".join(f"{f}={v:.2f}" for f, v in zip(FEATURES, x)))
print(f"average prediction {base:.3f}  ->  this applicant {model.predict_proba(x[None])[0, 1]:.3f}")
for j in np.argsort(phi):
    print(f"  {FEATURES[j]:15} {phi[j]:+.3f}")
print(f"sum of Shapley values {phi.sum():+.3f} = prediction - average {model.predict_proba(x[None])[0, 1] - base:+.3f}")

# %%
# 3. Partial dependence: average prediction as one feature sweeps its range.
print("\npartial dependence of P(repaid) on late_payments:")
for v in range(0, 5):
    Z = X_test.copy()
    Z[:, 3] = v
    print(f"  late_payments={v}: {model.predict_proba(Z)[:, 1].mean():.3f}")

# %%
# 4. A counterfactual: the smallest change (here: fewer late payments, then
#    lower debt) that flips the decision to "approve" (P >= 0.5).
cf = x.copy()
steps = []
while model.predict_proba(cf[None])[0, 1] < 0.5:
    if cf[3] > 0:
        cf[3] -= 1; steps.append("one fewer late payment")
    elif cf[1] > 0.05:
        cf[1] -= 0.05; steps.append("debt ratio -0.05")
    else:
        break
print(f"\ncounterfactual: {len(steps)} changes -> P(repaid) {model.predict_proba(cf[None])[0, 1]:.3f}")
print("  " + "; ".join(f"{s} x{steps.count(s)}" for s in dict.fromkeys(steps)))

# %%
# 5. When importance misleads: add a near-copy of income ("salary_band",
#    correlation ~0.98). The model can use either, so shuffling one alone
#    hurts little -- both look unimportant, although income matters.
X2 = np.column_stack([X, income + rng.normal(0, 3, n)])
idx_train, idx_test = train_test_split(np.arange(n), test_size=0.3, random_state=0)   # same split as before
X2_train, X2_test = X2[idx_train], X2[idx_test]
m2 = GradientBoostingClassifier(random_state=0).fit(X2_train, y[idx_train])
imp2 = permutation_importance(m2, X2_test, y[idx_test])
print(f"\nwith a correlated copy (corr {np.corrcoef(income, X2[:, 5])[0, 1]:.2f}):")
for name, j in [("income", 0), ("salary_band", 5), ("income (alone, before)", None)]:
    val = imp[0] if j is None else imp2[j]
    print(f"  {name:24} {val:+.3f}")

# %%
# Explanations answer narrow questions. Permutation importance is about THIS
# model and THIS data, not about the world; with correlated features it
# splits credit unpredictably. Shapley values add up exactly to the
# prediction, but depend on the background sample. A counterfactual is
# actionable -- unless it asks someone to change something they cannot.
# Try: compute Shapley values for an approved applicant, and add "age" to the
# counterfactual search. Would "be older" be an acceptable explanation?
