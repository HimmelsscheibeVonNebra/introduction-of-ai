# Explaining a black-box loan model
# A gradient-boosted model predicts whether a (made-up) loan is repaid. We ask
# it four questions, each with its own tool:
#   which features matter overall?          -> permutation importance
#   why THIS prediction?                    -> Shapley values
#   how does the output move with a feature? -> partial dependence
#   what would have to change?              -> a counterfactual
# Then we build a case where the importance ranking misleads.

# %%
from itertools import permutations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

# Made-up loan applicants; 1 = repaid. The hidden rule does NOT use age.
rng = np.random.default_rng(0)
n = 4000
FEATURES = ["income", "debt_ratio", "years_employed", "late_payments", "age"]
income = rng.normal(50, 15, n).clip(10, 120)     # income, thousands per year
debt_ratio = rng.beta(2, 5, n)                   # share of income spent on debt, between 0 and 1
years = rng.exponential(5, n).clip(0, 40)        # years in the current job
late = rng.poisson(0.7, n)                       # number of late payments in the past
age = rng.normal(40, 12, n).clip(20, 75)
X = np.column_stack([income, debt_ratio, years, late, age])
logit = 0.04 * (income - 50) - 4.0 * (debt_ratio - 0.3) + 0.08 * years - 0.9 * late + 0.6
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# The black box: 100 small decision trees added together.
model = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
print(f"test accuracy {model.score(X_test, y_test):.3f}")

# %%
# 1. Permutation importance (a GLOBAL explanation).
# Shuffle one column so it no longer matches its rows, and measure how much
# the accuracy drops. A big drop means the model relies on that feature.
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
print("permutation importance (accuracy drop when the column is shuffled):")
for j in np.argsort(-imp):
    print(f"  {FEATURES[j]:15} {imp[j]:+.3f}")

# %%
# 2. Shapley values for ONE applicant (a LOCAL explanation).
# Imagine revealing this applicant's features to the model one at a time and
# watching the average prediction move. A feature's Shapley value is how much
# it moves the prediction, averaged over ALL orders of revealing.
# Features not revealed yet are filled in from 200 background applicants,
# so "not revealed" means "like a typical applicant".
background = X_train[rng.choice(len(X_train), 200, replace=False)]
x = X_test[np.argmin(model.predict_proba(X_test)[:, 1])]     # the applicant the model trusts least
print("applicant: " + ", ".join(f"{f}={v:.2f}" for f, v in zip(FEATURES, x)))

cache = {}                                       # remembers answers so each group is computed once


def value(revealed):
    # Average P(repaid) when the features in `revealed` take this applicant's
    # values and all the other features come from the background applicants.
    key = tuple(sorted(revealed))
    if key not in cache:
        Z = background.copy()
        Z[:, list(key)] = x[list(key)]
        cache[key] = model.predict_proba(Z)[:, 1].mean()
    return cache[key]


phi = np.zeros(len(FEATURES))
orders = list(permutations(range(len(FEATURES))))           # every order of the 5 features
for order in orders:
    revealed = []
    for j in order:
        before = value(revealed)
        revealed.append(j)
        phi[j] += value(revealed) - before                   # how much revealing j moved the prediction
phi = phi / len(orders)

base = value([])
pred = model.predict_proba(x[None])[0, 1]
print(f"{len(orders)} orders, {len(cache)} different groups of features asked")
print(f"average prediction {base:.3f}  ->  this applicant {pred:.3f}")
for j in np.argsort(phi):
    print(f"  {FEATURES[j]:15} {phi[j]:+.3f}")
print(f"sum of Shapley values {phi.sum():+.3f} = prediction - average {pred - base:+.3f}")

# %%
# 3. Partial dependence: give EVERY test applicant the same number of late
# payments, and see how the average prediction moves.
print("partial dependence of P(repaid) on late_payments:")
for v in range(0, 5):
    Z = X_test.copy()
    Z[:, 3] = v
    print(f"  late_payments={v}: {model.predict_proba(Z)[:, 1].mean():.3f}")

# %%
# 4. A counterfactual: the smallest change that flips the decision to
# "approve" (P >= 0.5). Our simple search first removes late payments, then
# lowers the debt ratio in steps of 0.05.
cf = x.copy()
steps = []
while model.predict_proba(cf[None])[0, 1] < 0.5:
    if cf[3] > 0:
        cf[3] -= 1
        steps.append("one fewer late payment")
    elif cf[1] > 0.05:
        cf[1] -= 0.05
        steps.append("debt ratio -0.05")
    else:
        break
print(f"counterfactual: {len(steps)} changes -> P(repaid) {model.predict_proba(cf[None])[0, 1]:.3f}")
print("  " + "; ".join(f"{s} x{steps.count(s)}" for s in dict.fromkeys(steps)))

# %%
# 5. When importance misleads: add a near-copy of income ("salary_band",
# correlation about 0.98) and train again. The model can use either one, so
# shuffling only one of them hurts little -- both look unimportant, although
# the information in them matters.
X2 = np.column_stack([X, income + rng.normal(0, 3, n)])
idx_train, idx_test = train_test_split(np.arange(n), test_size=0.3, random_state=0)   # the same split as before
X2_train, X2_test = X2[idx_train], X2[idx_test]
m2 = GradientBoostingClassifier(random_state=0).fit(X2_train, y[idx_train])
imp2 = permutation_importance(m2, X2_test, y[idx_test])
print(f"with a correlated copy (correlation {np.corrcoef(income, X2[:, 5])[0, 1]:.2f}):")
print(f"  income                   {imp2[0]:+.3f}")
print(f"  salary_band              {imp2[5]:+.3f}")
print(f"  income (alone, before)   {imp[0]:+.3f}")

# %%
# Each tool answers a narrow question. Permutation importance is about THIS
# model and THIS data, not about the world, and correlated features split it
# unpredictably. Shapley values add up exactly to the prediction minus the
# average, but depend on the background sample. A counterfactual is useful
# advice -- unless it asks for something a person cannot change.
# Try: compute Shapley values for an applicant the model approves, and let
# the counterfactual search change age too. Is "be older" an acceptable
# explanation?
