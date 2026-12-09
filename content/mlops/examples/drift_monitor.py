# Monitoring for drift
# A model is trained on last year's data and deployed. Month by month the
# incoming data changes (DATA drift), and later the relationship between
# inputs and the label changes too (CONCEPT drift). Labels arrive late, so we
# watch the INPUTS with the Population Stability Index (PSI) and a
# Kolmogorov-Smirnov test, and check accuracy whenever labels do arrive.

# %%
import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)


def make_month(n, shift=0.0, concept=0.0):
    """Two features; the label depends mostly on x1. `shift` moves the
    distribution of x0; `concept` changes how the label depends on x1."""
    x0 = rng.normal(50 + shift, 10, n)
    x1 = rng.normal(0, 1, n)
    logit = 0.05 * (x0 - 50) + (2.0 - concept) * x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return np.column_stack([x0, x1]), y


def psi(expected, actual, bins=10):
    """Population Stability Index. Rule of thumb: <0.1 stable, 0.1-0.25 watch, >0.25 act."""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


# %%
X_ref, y_ref = make_month(5000)
model = LogisticRegression().fit(X_ref, y_ref)
print(f"accuracy at deployment: {model.score(X_ref, y_ref):.3f}\n")

# months 3-7: x0 drifts upwards, then stays; from month 8 the concept flips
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
