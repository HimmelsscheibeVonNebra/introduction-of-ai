# Underfitting, overfitting and why we hold data back
# Fit polynomials of degree 1, 4 and 15 to 20 noisy points from a sine curve.
# Training error always falls as the model gets more flexible; error on NEW
# data does not. That gap is overfitting.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)


def true_function(x):
    return np.sin(2 * np.pi * x)


x_train = np.sort(rng.random(20))
y_train = true_function(x_train) + rng.normal(0, 0.25, size=20)
x_test = rng.random(200)                        # new data from the same process
y_test = true_function(x_test) + rng.normal(0, 0.25, size=200)


def mse(y, y_hat):
    return float(np.mean((y - y_hat) ** 2))


# %%
print(f"{'degree':>6}  {'train MSE':>10}  {'test MSE':>10}")
fits = {}
for degree in range(0, 16):
    coeffs = np.polyfit(x_train, y_train, degree)
    fits[degree] = coeffs
    train_err = mse(y_train, np.polyval(coeffs, x_train))
    test_err = mse(y_test, np.polyval(coeffs, x_test))
    if degree in (0, 1, 2, 3, 4, 6, 9, 12, 15):
        print(f"{degree:>6}  {train_err:>10.3f}  {test_err:>10.3f}")

# %%
grid = np.linspace(0, 1, 400)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, degree, label in zip(axes, [1, 4, 15], ["underfit", "good fit", "overfit"]):
    ax.plot(grid, true_function(grid), color="gray", linestyle="--", label="true function")
    ax.plot(grid, np.polyval(fits[degree], grid), color="#4f46c8", linewidth=2, label="model")
    ax.scatter(x_train, y_train, s=18, color="#d9480f", zorder=3, label="training data")
    ax.set_title(f"degree {degree}: {label}")
    ax.set_ylim(-2, 2)
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig("overfitting.png", dpi=110)
print("saved overfitting.png")
# notebook-only: plt.show()

# %%
# Degree 0-1 cannot bend: high error everywhere (underfitting, high bias).
# Degree 15 threads through every training point and swings wildly in
# between: tiny training error, large test error (overfitting, high variance).
# Try: use 200 training points instead of 20. Does degree 15 still overfit?
