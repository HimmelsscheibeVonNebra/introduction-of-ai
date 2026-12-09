# Measuring fairness in a hiring model
# Synthetic applicants from two groups, A and B. The historical hiring
# decisions were biased against group B, and one ordinary-looking feature --
# the applicant's postcode area -- is strongly tied to group membership.
# We train a screening model without the group attribute, measure three
# common fairness criteria, and see what happens when we try to equalise
# them. (Synthetic data: no real people or groups are described.)

# %%
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n = 20000
group = rng.integers(0, 2, n)                                    # 0 = A, 1 = B
skill = rng.normal(-0.4 * group, 1, n)     # what we would like to hire on; B had fewer opportunities
experience = np.clip(rng.normal(5 + skill, 2, n), 0, None)
test_score = skill + rng.normal(0, 0.8, n) - 0.3 * group         # a test slightly unfair to B
postcode = (rng.random(n) < np.where(group == 1, 0.85, 0.15)).astype(int)   # proxy for group
qualified = (skill + rng.normal(0, 0.5, n) > 0.3).astype(int)    # "truly would do well"
# historical decisions: based on qualification, but B was hired less often
hired = ((qualified == 1) & (rng.random(n) < np.where(group == 1, 0.55, 0.9))).astype(int)

X_full = np.column_stack([experience, test_score, postcode, group])
X_blind = X_full[:, :3]                                           # "fairness through unawareness"
idx_tr, idx_te = train_test_split(np.arange(n), test_size=0.4, random_state=0)
print(f"historical hire rate: A {hired[group == 0].mean():.2f}, B {hired[group == 1].mean():.2f}")
print(f"truly qualified:      A {qualified[group == 0].mean():.2f}, B {qualified[group == 1].mean():.2f}")
print(f"postcode agrees with group for {np.mean(postcode == group):.0%} of applicants\n")


def metrics(sel, label=""):
    """sel: 0/1 selections for the test set. Ground truth: 'qualified'."""
    g, q = group[idx_te], qualified[idx_te]
    rate = [sel[g == k].mean() for k in (0, 1)]
    tpr = [sel[(g == k) & (q == 1)].mean() for k in (0, 1)]               # equal opportunity
    prec = [q[(g == k) & (sel == 1)].mean() for k in (0, 1)]              # calibration-style check
    acc = (sel == q).mean()
    print(f"{label:34s} selected A {rate[0]:.2f} B {rate[1]:.2f} | qualified selected "
          f"A {tpr[0]:.2f} B {tpr[1]:.2f} | selected who are qualified A {prec[0]:.2f} B {prec[1]:.2f} | acc {acc:.3f}")


def fit(X):
    m = LogisticRegression(max_iter=1000).fit(X[idx_tr], hired[idx_tr])
    return m.predict_proba(X[idx_te])[:, 1]


# %%
# The model learns from biased labels. Dropping the group column does not
# help much: the postcode carries the same information.
p_full, p_blind = fit(X_full), fit(X_blind)
metrics((p_full >= 0.5).astype(int), "with group attribute")
metrics((p_blind >= 0.5).astype(int), "group attribute dropped")
p_noproxy = fit(X_full[:, :2])
metrics((p_noproxy >= 0.5).astype(int), "group and postcode dropped")

# %%
# Post-processing: choose a separate threshold per group.
g = group[idx_te]


def per_group(p, target_fn):
    sel = np.zeros(len(p), dtype=int)
    for k in (0, 1):
        ts = np.linspace(0.01, 0.99, 99)
        best = min(ts, key=lambda t: abs(target_fn(p[g == k] >= t, k)))
        sel[g == k] = p[g == k] >= best
    return sel


overall_rate = (p_blind >= 0.5).mean()
sel_dp = per_group(p_blind, lambda s, k: s.mean() - overall_rate)
q = qualified[idx_te]
target_tpr = (p_blind >= 0.5)[q == 1].mean()
sel_eo = per_group(p_blind, lambda s, k: s[q[g == k] == 1].mean() - target_tpr)
print()
metrics(sel_dp, "thresholds for equal selection")
metrics(sel_eo, "thresholds for equal opportunity")

# %%
# Fixing one criterion breaks another: when the groups' base rates or score
# distributions differ, demographic parity, equal opportunity and equal
# precision cannot all hold at once (except for a perfect model). Which one
# matters is a decision about the setting -- and the labels themselves
# (past hiring) carried the bias. Here we could measure against the true
# "qualified" column; in practice it is unknown, which is the hardest part.
# Try: train on "qualified" instead of "hired" -- how much of the gap was in the labels?
