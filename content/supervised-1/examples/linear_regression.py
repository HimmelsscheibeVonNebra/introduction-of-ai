# Linear regression three ways
# Predict disease progression one year later from body-mass index (the
# scikit-learn diabetes dataset, 442 patients). Fit the same line with the
# closed-form least-squares solution, with gradient descent, and with
# scikit-learn -- they must agree.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split

data = load_diabetes(scaled=False)
bmi = data.data[:, data.feature_names.index("bmi")]
y = data.target
print(f"{len(y)} patients, BMI {bmi.min():.1f}-{bmi.max():.1f}, target {y.min():.0f}-{y.max():.0f}")

# %%
# 1. Closed form: add a column of ones for the intercept, then solve the
#    normal equations (X^T X) w = X^T y.
X = np.column_stack([np.ones_like(bmi), bmi])
w_closed = np.linalg.solve(X.T @ X, X.T @ y)

# 2. Gradient descent on the mean squared error. Standardise the feature
#    first, or the steps would have to be tiny.
mu, sd = bmi.mean(), bmi.std()
Xs = np.column_stack([np.ones_like(bmi), (bmi - mu) / sd])
w = np.zeros(2)
for step in range(500):
    grad = 2 / len(y) * Xs.T @ (Xs @ w - y)
    w -= 0.1 * grad
w_gd = np.array([w[0] - w[1] * mu / sd, w[1] / sd])     # back to BMI units

# 3. scikit-learn
lr = LinearRegression().fit(bmi.reshape(-1, 1), y)

print(f"closed form:      y = {w_closed[0]:8.2f} + {w_closed[1]:.3f} * BMI")
print(f"gradient descent: y = {w_gd[0]:8.2f} + {w_gd[1]:.3f} * BMI")
print(f"scikit-learn:     y = {lr.intercept_:8.2f} + {lr.coef_[0]:.3f} * BMI")

# %%
# How good is it? Use all 10 features and compare with a constant baseline.
X_train, X_test, y_train, y_test = train_test_split(data.data, y, random_state=0)
baseline_mse = np.mean((y_test - y_train.mean()) ** 2)
for name, model in [("BMI only", None), ("all 10 features", LinearRegression()),
                    ("all 10 + ridge", Ridge(alpha=1.0))]:
    if model is None:
        model = LinearRegression().fit(X_train[:, [2]], y_train)
        pred = model.predict(X_test[:, [2]])
    else:
        pred = model.fit(X_train, y_train).predict(X_test)
    mse = np.mean((y_test - pred) ** 2)
    r2 = 1 - mse / baseline_mse
    print(f"{name:16} test MSE {mse:7.0f}   R^2 vs. predicting the mean: {r2:.2f}")

# %%
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(bmi, y, s=10, alpha=0.5, color="#4f46c8", label="patients")
grid = np.linspace(bmi.min(), bmi.max(), 2)
ax.plot(grid, w_closed[0] + w_closed[1] * grid, color="#d9480f", linewidth=2, label="least-squares line")
ax.set_xlabel("body-mass index (kg/m²)")
ax.set_ylabel("disease progression after 1 year")
ax.legend()
fig.tight_layout()
fig.savefig("linreg.png", dpi=110)
print("saved linreg.png")
# notebook-only: plt.show()
