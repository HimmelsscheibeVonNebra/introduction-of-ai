# Linear regression three ways
# Predict how much a disease progresses in one year from body-mass index (the
# scikit-learn diabetes data, 442 patients). Fit the same line with the exact
# least-squares formula, with gradient descent and with scikit-learn: they must
# agree. Then measure how good the predictions are, and try regularisation.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load the data bundled with scikit-learn: one row per patient. We keep the
# BMI column as the input (x) and the progression score as the answer (y).
data = load_diabetes(scaled=False)
bmi = data.data[:, data.feature_names.index("bmi")]
y = data.target
print(f"{len(y)} patients, BMI {bmi.min():.1f}-{bmi.max():.1f}, progression {y.min():.0f}-{y.max():.0f}")

# %%
# 1. The exact formula. A column of ones lets the line have an intercept;
#    np.linalg.solve then solves the "normal equations" (X^T X) w = X^T y.
X = np.column_stack([np.ones_like(bmi), bmi])
w_exact = np.linalg.solve(X.T @ X, X.T @ y)

# 2. Gradient descent: start with w = (0, 0) and walk downhill on the MSE.
#    Standardise BMI first, otherwise the steps would have to be tiny.
mu, sd = bmi.mean(), bmi.std()
Xs = np.column_stack([np.ones_like(bmi), (bmi - mu) / sd])
w = np.zeros(2)
for step in range(501):
    # Prediction minus truth, for all 442 patients at once.
    errors = Xs @ w - y
    if step in (0, 10, 50, 100, 500):
        print(f"step {step:3}: MSE {np.mean(errors ** 2):9.1f}")
    # The gradient points uphill on the MSE; we step the opposite way, and 0.1
    # (the learning rate) says how big each step is.
    gradient = 2 / len(y) * Xs.T @ errors
    w = w - 0.1 * gradient
w_gd = np.array([w[0] - w[1] * mu / sd, w[1] / sd])     # back to BMI units

# 3. scikit-learn does the same in one line.
lr = LinearRegression().fit(bmi.reshape(-1, 1), y)

print(f"exact formula:    y = {w_exact[0]:8.2f} + {w_exact[1]:.3f} * BMI")
print(f"gradient descent: y = {w_gd[0]:8.2f} + {w_gd[1]:.3f} * BMI")
print(f"scikit-learn:     y = {lr.intercept_:8.2f} + {lr.coef_[0]:.3f} * BMI")

# %%
# How good is it? Hold out test patients and compare with a baseline that
# always predicts the average of the training patients. R^2 = 1 - MSE / baseline MSE.
X_train, X_test, y_train, y_test = train_test_split(data.data, y, random_state=0)
baseline_mse = np.mean((y_test - y_train.mean()) ** 2)
print(f"baseline (always the average): test MSE {baseline_mse:.0f}")
bmi_only = LinearRegression().fit(X_train[:, [2]], y_train)
all_ten = LinearRegression().fit(X_train, y_train)
for name, pred in [("BMI only", bmi_only.predict(X_test[:, [2]])),
                   ("all 10 features", all_ten.predict(X_test))]:
    mse = np.mean((y_test - pred) ** 2)
    print(f"{name:16} test MSE {mse:5.0f}   R^2 = {1 - mse / baseline_mse:.2f}")

# %%
# Regularisation: a penalty on big weights. Features are standardised first so
# the penalty treats them fairly. Ridge shrinks every weight; lasso sets some to 0.
models = {"plain": LinearRegression(), "ridge (alpha=10)": Ridge(alpha=10), "lasso (alpha=5)": Lasso(alpha=5)}
print(f"{'feature':8}" + "".join(f"{name:>18}" for name in models))
weights = {}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(X_train, y_train)
    weights[name] = pipe[-1].coef_
for i, feature in enumerate(data.feature_names):
    print(f"{feature:8}" + "".join(f"{weights[name][i]:18.1f}" for name in models))
print("weights that are exactly 0 in lasso:", int(np.sum(weights["lasso (alpha=5)"] == 0)))
# Why do plain weights for s1 and s2 look so odd? Those two columns are
# strongly correlated (they carry nearly the same information).
print(f"correlation of s1 and s2: {np.corrcoef(data.data[:, 4], data.data[:, 5])[0, 1]:.2f}")

# %%
# Draw the patients and the least-squares line.
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(bmi, y, s=10, alpha=0.5, color="#4f46c8", label="patients")
grid = np.linspace(bmi.min(), bmi.max(), 2)
ax.plot(grid, w_exact[0] + w_exact[1] * grid, color="#d9480f", linewidth=2, label="least-squares line")
ax.set_xlabel("body-mass index (kg/m²)")
ax.set_ylabel("disease progression after 1 year")
ax.legend()
fig.tight_layout()
fig.savefig("linreg.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Try: in the gradient-descent loop, change the step size 0.1 to 1.2. What
# happens to the MSE? (Compare the calculus chapter on the learning rate.)
