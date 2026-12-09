# From a messy table to model-ready numbers
# Real data has missing values, text categories and features on very
# different scales. A scikit-learn Pipeline learns every preparation step from
# the TRAINING data only and applies the same steps to new data.

# %%
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# A made-up table: did a student pass the course?
rng = np.random.default_rng(1)
n = 300
df = pd.DataFrame({
    "study_hours": rng.gamma(4, 2.5, n).round(1),                     # 0-40
    "attendance": rng.uniform(0.4, 1.0, n).round(2),                  # fraction
    "major": rng.choice(["CS", "EE", "Business", "Design"], n),
    "prior_gpa": rng.normal(3.2, 0.4, n).clip(0, 4.5).round(2),
})
logit = 0.25 * df.study_hours + 4 * df.attendance + 1.2 * (df.prior_gpa - 3) - 6.5
df["passed"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
# Damage the data the way real data is damaged:
df.loc[rng.choice(n, 25, replace=False), "study_hours"] = np.nan
df.loc[rng.choice(n, 10, replace=False), "major"] = np.nan

print(df.head(8))
print("\nmissing values per column:\n", df.isna().sum())
print("\nclass balance:", df.passed.value_counts().to_dict())

# %%
X = df.drop(columns="passed")
y = df["passed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)       # keep the class balance
print(f"\ntrain {len(X_train)} rows, test {len(X_test)} rows")

numeric = ["study_hours", "attendance", "prior_gpa"]
categorical = ["major"]
prepare = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
model = Pipeline([("prepare", prepare), ("classify", LogisticRegression())])
model.fit(X_train, y_train)

# %%
features = model.named_steps["prepare"].get_feature_names_out()
print("\nmodel inputs after preparation:", list(features))
print("first training row before:", X_train.iloc[0].to_dict())
print("first training row after: ", model.named_steps["prepare"].transform(X_train.iloc[:1]).round(2)[0])
print(f"\ntest accuracy: {model.score(X_test, y_test):.3f}")

# %%
# The imputer's medians, the scaler's means and the encoder's categories were
# all computed from X_train alone. Computing them on the full table first
# would leak information from the test set into training (Chapter 16).
