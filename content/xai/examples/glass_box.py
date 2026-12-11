# Glass-box models: explanations you can read off the model
# Some models are simple enough to read: a weighted sum (logistic regression)
# or a few if-then rules (a small decision tree). We train both on made-up
# loan data, read their explanations directly, and compare their accuracy
# with a black-box model that has no such simple reading.

# %%
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# Made-up loan applicants (the same data as explain_tabular.py: same seed, same rule).
rng = np.random.default_rng(0)
n = 4000
FEATURES = ["income", "debt_ratio", "years_employed", "late_payments", "age"]
income = rng.normal(50, 15, n).clip(10, 120)     # income, thousands per year
debt_ratio = rng.beta(2, 5, n)                   # share of income spent on debt, between 0 and 1
years = rng.exponential(5, n).clip(0, 40)        # years in the current job
late = rng.poisson(0.7, n)                       # number of late payments in the past
age = rng.normal(40, 12, n).clip(20, 75)
X = np.column_stack([income, debt_ratio, years, late, age])

# The hidden rule that decides who repays. It does NOT use age.
logit = 0.04 * (income - 50) - 4.0 * (debt_ratio - 0.3) + 0.08 * years - 0.9 * late + 0.6
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)     # 1 = repaid, 0 = did not repay
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
print(f"{len(X_train)} training and {len(X_test)} test applicants; {y.mean():.0%} repaid")

# %%
# Model 1: logistic regression. Its whole explanation is one weight per
# feature plus a starting score.
logreg = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print(f"logistic regression test accuracy {logreg.score(X_test, y_test):.3f}")
print("learned weights (the hidden rule used +0.04, -4.0, +0.08, -0.9 and 0 for age):")
for name, w in zip(FEATURES, logreg.coef_[0]):
    print(f"  {name:15} {w:+.4f}")
print(f"  {'starting score':15} {logreg.intercept_[0]:+.4f}")

# %%
# Explaining ONE applicant by hand: every feature adds weight x value to the
# score, and the sigmoid 1 / (1 + e^(-score)) turns the score into a probability.
x = X_test[0]
score = logreg.intercept_[0]
print(f"  {'starting score':15} {score:+.4f}")
for name, w, v in zip(FEATURES, logreg.coef_[0], x):
    print(f"  {name:15} {w:+.4f} x {v:7.3f} = {w * v:+.3f}")
    score = score + w * v
prob = 1 / (1 + np.exp(-score))
print(f"total score {score:+.3f} -> P(repaid) {prob:.3f}   (scikit-learn says {logreg.predict_proba(x[None])[0, 1]:.3f})")

# %%
# Model 2: a decision tree that may ask only two questions in a row. It
# prints as if-then rules that anyone can follow.
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_train, y_train)
print(export_text(tree, feature_names=FEATURES, decimals=2))
print(f"depth-2 tree test accuracy {tree.score(X_test, y_test):.3f}")

# %%
# The black box, for comparison: gradient boosting adds up 100 small trees.
boost = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
print("test accuracy:")
print(f"  logistic regression {logreg.score(X_test, y_test):.3f}")
print(f"  depth-2 tree        {tree.score(X_test, y_test):.3f}")
print(f"  gradient boosting   {boost.score(X_test, y_test):.3f}")

# %%
# Here the readable weighted sum is even a little MORE accurate than the
# black box, because the hidden rule happens to be a weighted sum too. Its
# weights come close to that rule, with a weight near 0 for age. When a
# glass-box model is this good, its explanation is not an approximation of
# the model: it IS the model.
# Try: give the tree max_depth=3 or 4. How does the accuracy change, and can
# you still read the rules?
