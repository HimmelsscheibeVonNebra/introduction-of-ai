# From a messy table to model-ready numbers
# Real data has missing values, words instead of numbers, and columns on very
# different scales. We fix each problem by hand first, then let a scikit-learn
# Pipeline do the same steps, learning them from the training rows only.

# %%
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# A made-up table: 300 students, and whether each passed a course.
# (gamma, uniform and normal are just ways to draw random numbers with a chosen
# shape; the fixed seed 1 makes every run give the same table.)
rng = np.random.default_rng(1)
n = 300
df = pd.DataFrame({
    "study_hours": rng.gamma(4, 2.5, n).round(1),        # hours per week, about 0-40
    "attendance": rng.uniform(0.4, 1.0, n).round(2),     # share of classes attended
    "major": rng.choice(["CS", "EE", "Business", "Design"], n),
    "prior_gpa": rng.normal(3.2, 0.4, n).clip(0, 4.5).round(2),
})
# Whether a student passes depends on the columns plus some luck, so that
# there is a real pattern for a model to learn.
score = 0.25 * df.study_hours + 4 * df.attendance + 1.2 * (df.prior_gpa - 3) - 6.5
df["passed"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
# Damage the table the way real tables are damaged: some cells are empty.
df.loc[rng.choice(n, 25, replace=False), "study_hours"] = np.nan
df.loc[rng.choice(n, 10, replace=False), "major"] = np.nan

print(df.head(8))
print("\nmissing values per column:\n", df.isna().sum())
print("\nclass balance (0 = failed, 1 = passed):", df.passed.value_counts().to_dict())

# %%
# Split FIRST, before looking at any statistics: the test rows stay untouched.
X = df.drop(columns="passed")
y = df["passed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
print(f"train {len(X_train)} rows, test {len(X_test)} rows")

# %%
# Fix 1, by hand: fill empty study_hours with the MEDIAN of the training rows.
median_hours = X_train["study_hours"].median()
print("median study hours (training rows):", median_hours)
hours_filled = X_train["study_hours"].fillna(median_hours)

# Fix 2, by hand: standardise = (value - mean) / standard deviation.
mean_hours = hours_filled.mean()
sd_hours = np.std(hours_filled)
print(f"mean {mean_hours:.2f}, standard deviation {sd_hours:.2f}")
first = X_train.iloc[0]
print(f"first training row: {first['study_hours']} hours -> standardised {(first['study_hours'] - mean_hours) / sd_hours:.2f}")

# Fix 3, by hand: one-hot encoding turns one word column into 0/1 columns,
# one column per possible word.
print(pd.get_dummies(pd.Series(["CS", "EE", "Business", "Design", "CS"]), dtype=int))

# %%
# The same steps as one Pipeline. fit() learns medians, means, standard
# deviations and categories from the training rows only.
numeric = ["study_hours", "attendance", "prior_gpa"]
categorical = ["major"]
prepare = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
model = Pipeline([("prepare", prepare), ("classify", LogisticRegression())])
model.fit(X_train, y_train)

print("model inputs after preparation:", list(model.named_steps["prepare"].get_feature_names_out()))
print("first training row before:", X_train.iloc[0].to_dict())
print("first training row after: ", model.named_steps["prepare"].transform(X_train.iloc[:1]).round(2)[0])

# %%
# Is the model any good? Compare with a baseline that always says "failed".
baseline = (y_test == 0).mean()
print(f"baseline (always 'failed'): {baseline:.3f}")
print(f"model test accuracy:        {model.score(X_test, y_test):.3f}")

# %%
# Try: replace the one-hot step with numbers (CS = 1, EE = 2, ...). Does the
# accuracy change here? Why could it matter for other data?
