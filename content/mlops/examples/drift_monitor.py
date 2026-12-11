# Monitoring for drift
# A model is trained on last year's data and deployed. Month by month the incoming data changes
# (DATA drift), and later the link between inputs and the right answer changes too (CONCEPT drift).
# Right answers (labels) arrive late, so we watch the INPUTS with the Population Stability Index (PSI)
# and a Kolmogorov-Smirnov (KS) test, and check accuracy whenever labels do arrive.

# %%
import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

# %%
# PSI by hand on a tiny example. Cut a feature into 3 ranges ("bins") and compare
# the share of data in each bin: at training time ("expected") versus now ("actual").
expected = [0.5, 0.3, 0.2]
actual = [0.3, 0.3, 0.4]

# For each bin: (actual share - expected share) * ln(actual share / expected share).
# Each term is zero if the share did not change, and positive otherwise. PSI is their sum.
psi_by_hand = 0.0
for e, a in zip(expected, actual):
    term = (a - e) * np.log(a / e)
    print(f"  expected {e:.1f}  actual {a:.1f}  term {term:.4f}")
    psi_by_hand = psi_by_hand + term
print("PSI by hand:", round(psi_by_hand, 4), " (between 0.1 and 0.25 means: watch)")

# %%
# The same idea as a reusable function that cuts a real feature into bins.
# The bin edges come from the training data, so each bin holds about 10% of it.
# The tiny 1e-6 stops a division by zero if a bin happens to be empty.
# Rule of thumb: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 act.
def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


# %%
# A made-up world to watch. Each month brings n customers with two features, x0 and x1.
# The answer (label 0 or 1) depends mostly on x1.
#   shift   moves the typical value of x0 (data drift)
#   concept weakens how strongly x1 decides the answer (concept drift)
rng = np.random.default_rng(0)


def make_month(n, shift=0.0, concept=0.0):
    x0 = rng.normal(50 + shift, 10, n)
    x1 = rng.normal(0, 1, n)
    logit = 0.05 * (x0 - 50) + (2.0 - concept) * x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return np.column_stack([x0, x1]), y


# %%
# Month 0: collect reference data, train the model, and remember how it scored at deployment.
X_ref, y_ref = make_month(5000)
model = LogisticRegression().fit(X_ref, y_ref)
print(f"accuracy at deployment: {model.score(X_ref, y_ref):.3f}\n")

# %%
# Twelve months. From month 3, x0 drifts upward (3 more each month, up to +15);
# from month 8, the concept flips (concept=4.0 reverses the effect of x1).
# For each month we compute PSI for both features, the KS test p-value (tiny p = "different"),
# and the accuracy. Then we choose an action using simple rules.
schedule = [(m, 3.0 * min(max(0, m - 2), 5), 4.0 if m >= 8 else 0.0) for m in range(1, 13)]
print("month  PSI(x0)  KS p(x0)  PSI(x1)  accuracy  action")
for month, shift, concept in schedule:
    X, y = make_month(2000, shift, concept)
    p0 = psi(X_ref[:, 0], X[:, 0])
    p1 = psi(X_ref[:, 1], X[:, 1])
    ks_p = ks_2samp(X_ref[:, 0], X[:, 0]).pvalue
    acc = model.score(X, y)
    if acc < 0.70:
        action = "accuracy alarm: retrain"
    elif p0 > 0.25:
        action = "input drift: investigate"
    elif p0 > 0.1:
        action = "watch"
    else:
        action = ""
    print(f"{month:>5}  {p0:7.3f}  {ks_p:8.3f}  {p1:7.3f}  {acc:8.3f}  {action}")

# %%
# Months 3-7: feature x0 drifts. PSI rises and the KS test flags the shift,
# yet accuracy barely moves -- the model hardly uses x0. Input drift is a
# warning, not proof of failure. From month 8 the CONCEPT changes: the
# inputs look exactly as before (PSI unchanged), but accuracy collapses.
# Only labelled data reveals that.
# Try: retrain on month-8 data and rerun months 9-12.
